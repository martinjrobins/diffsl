use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::ast::{Ast, AstKind, Name};

use super::{env::Env, DiscreteModel, Tensor, TensorBlock};

/// For each group of intermediate tensors, the stages of the group. A stage has the positions of its
/// tensors in [TensorGroup::defns].
pub(crate) type GroupStages = HashMap<TensorGroup, Vec<Vec<usize>>>;

/// The part of a [DiscreteModel] that a tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorGroup {
    Input,
    Constant,
    InputDep,
    TimeDep,
    State,
    StateDot,
    StateDep,
    StateDepPostF,
    DStateDep,
    /// `M`, `F`, `out`, `reset` and `stop`
    Result,
}

impl TensorGroup {
    /// The groups of intermediate tensors. The tensors of one group are calculated together, in
    /// the order of their definition.
    pub const DEFINITIONS: [TensorGroup; 6] = [
        TensorGroup::Constant,
        TensorGroup::InputDep,
        TensorGroup::TimeDep,
        TensorGroup::StateDep,
        TensorGroup::StateDepPostF,
        TensorGroup::DStateDep,
    ];

    /// The tensors of a group of intermediate tensors, in the order of their definition. Empty for
    /// the other groups.
    pub(crate) fn defns<'a>(self, model: &'a DiscreteModel) -> &'a [Tensor<'a>] {
        match self {
            TensorGroup::Constant => model.constant_defns(),
            TensorGroup::InputDep => model.input_dep_defns(),
            TensorGroup::TimeDep => model.time_dep_defns(),
            TensorGroup::StateDep => model.state_dep_defns(),
            TensorGroup::StateDepPostF => model.state_dep_post_f_defns(),
            TensorGroup::DStateDep => model.dstate_dep_defns(),
            TensorGroup::Input
            | TensorGroup::State
            | TensorGroup::StateDot
            | TensorGroup::Result => &[],
        }
    }

    /// The stages that a backend must use for each group of intermediate tensors. A barrier is necessary after each stage. Without threads there are no barriers,
    /// thus each group is one stage in the order of the source.
    #[cfg_attr(not(any(feature = "llvm", feature = "cranelift")), allow(dead_code))]
    pub(crate) fn stages_for_codegen(model: &DiscreteModel, threaded: bool) -> GroupStages {
        let graph = threaded.then(|| TensorDepGraph::new(model));
        Self::DEFINITIONS
            .into_iter()
            .map(|group| {
                let stages = match &graph {
                    Some(graph) => graph.merged_stage_positions(group),
                    None => match group.defns(model).len() {
                        0 => vec![],
                        n => vec![(0..n).collect()],
                    },
                };
                (group, stages)
            })
            .collect()
    }
}

/// How a tensor reads the elements of another tensor.
///
/// An iteration is the index in the loop of one block, from 0 to the length of the block. For a
/// matrix-vector product, it is the index of the output row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadAccess {
    /// Iteration `i` reads only the element that iteration `i` of the other tensor wrote, and the
    /// two blocks have the same [ThreadPartition](super::ThreadPartition). Thus, the same thread
    /// calculates the two iterations, and no barrier is necessary.
    SameIteration,
    /// All other reads. The other tensor must be complete before the read.
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorRead {
    /// Index of the node that is read
    pub node: usize,
    pub access: ReadAccess,
}

/// The elements of a tensor that iteration `i` of a block reads: element `start + i`, for `i` from 0
/// to the length of the block. `len` is the length of the slice, or `None` if there is no slice.
struct ElementRead {
    start: i64,
    len: Option<i64>,
}

/// The number of iterations of a block, if iteration `i` writes only element `i` of the block, and
/// if no other iteration writes this element. `None` for all other blocks.
fn iterations(block: &TensorBlock) -> Option<i64> {
    let (layout, expr_layout) = (block.layout(), block.expr_layout());
    if !layout.is_dense() || layout.rank() > 1 {
        return None;
    }
    let element_by_element = expr_layout.is_dense() && expr_layout.shape() == layout.shape();
    // for example the name of a state of length 1 in a scalar expression
    let one_element = layout.rank() == 0 && expr_layout.is_dense() && expr_layout.nnz() == 1;
    let row_contraction = layout.rank() == 1
        && expr_layout.rank() == 2
        && expr_layout.shape()[0] == layout.shape()[0];
    (element_by_element || one_element || row_contraction).then(|| layout.nnz() as i64)
}

/// Finds all the names that an expression of `block` reads. The second value is `None` if the read
/// is not of the form of [ElementRead].
fn collect_reads<'a>(
    expr: &'a Ast,
    block: &TensorBlock,
    reads: &mut Vec<(&'a str, Option<ElementRead>)>,
) {
    let other = |expr: &'a Ast, reads: &mut Vec<_>| {
        reads.extend(expr.get_dependents().into_iter().map(|name| (name, None)));
    };
    match &expr.kind {
        AstKind::Binop(binop) => {
            collect_reads(&binop.left, block, reads);
            collect_reads(&binop.right, block, reads);
        }
        AstKind::Monop(monop) => collect_reads(&monop.child, block, reads),
        AstKind::CallArg(arg) => collect_reads(&arg.expression, block, reads),
        AstKind::Call(call) if call.fn_name != "sum" => {
            // the first two arguments of interp1d are tables, and each iteration can read all of them
            let n_tables = if call.fn_name == "interp1d" { 2 } else { 0 };
            for (i, arg) in call.args.iter().enumerate() {
                if i < n_tables {
                    other(arg, reads);
                } else {
                    collect_reads(arg, block, reads);
                }
            }
        }
        AstKind::Name(name) => {
            reads.push((name.name, element_read(name, block)));
            if let Some(indice) = &name.indice {
                other(indice, reads);
            }
        }
        _ => other(expr, reads),
    }
}

fn element_read(name: &Name, block: &TensorBlock) -> Option<ElementRead> {
    // the output index of the block, not a contraction index
    if name.indices != block.indices() {
        return None;
    }
    let Some(indice) = &name.indice else {
        return Some(ElementRead {
            start: 0,
            len: None,
        });
    };
    let indice = indice.kind.as_indice()?;
    let start = Env::eval_const_integer_expr(&indice.first)?;
    let end = Env::eval_const_integer_expr(indice.last.as_ref()?)?;
    Some(ElementRead {
        start,
        len: Some(end - start),
    })
}

/// The access of a read in `block`. `source` is the tensor that is read, and `source_block` is the
/// block of this tensor if the read uses the name of a block.
fn read_access(
    block: &TensorBlock,
    read: &ElementRead,
    source: &Tensor,
    source_block: Option<usize>,
) -> ReadAccess {
    let same_iteration = || {
        let n = iterations(block)?;
        if !source.layout().is_dense() || source.rank() != block.rank() {
            return None;
        }
        // a scalar has no start index
        let start_of = |b: &TensorBlock| b.start().get(0).copied().unwrap_or(0);
        let (offset, len) = match source_block {
            Some(i) => {
                let named = &source.elmts()[i];
                (start_of(named), named.layout().nnz())
            }
            None => (0, source.nnz()),
        };
        if read.len.unwrap_or(len as i64) != n {
            return None;
        }
        let start = offset + read.start;
        // the blocks that write to the elements of the read, blocks of one tensor can overlap
        let mut writers = source.elmts().iter().filter(|b| {
            let len = b.shape().get(0).map_or(1, |&len| len as i64);
            start_of(b) < start + n && start < start_of(b) + len
        });
        let writer = writers.next()?;
        let same_thread = writer.thread_partition() == block.thread_partition();
        let only_writer = writers.next().is_none() && start_of(writer) == start;
        (only_writer && iterations(writer)? == n && same_thread).then_some(())
    };
    match same_iteration() {
        Some(()) => ReadAccess::SameIteration,
        None => ReadAccess::Other,
    }
}

#[derive(Debug, Clone)]
pub struct TensorNode {
    name: String,
    group: TensorGroup,
    reads: Vec<TensorRead>,
}

impl TensorNode {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn group(&self) -> TensorGroup {
        self.group
    }

    /// The nodes that this tensor reads, sorted by index and without duplicates. If one of the reads
    /// of a node is [ReadAccess::Other], then the access is [ReadAccess::Other].
    pub fn reads(&self) -> &[TensorRead] {
        &self.reads
    }
}

/// Dependencies between the tensors of a [DiscreteModel].
///
/// There is one node for each tensor, and one edge for each tensor that it reads. The time `t` and
/// the model index `N` are not tensors, and have no node.
#[derive(Debug, Clone)]
pub struct TensorDepGraph {
    nodes: Vec<TensorNode>,
}

impl TensorDepGraph {
    pub fn new(model: &DiscreteModel) -> Self {
        // a tensor comes after all the tensors that it reads
        let mut tensors: Vec<(TensorGroup, &Tensor)> = Vec::new();
        let mut add = |group, group_tensors: &mut dyn Iterator<Item = _>| {
            tensors.extend(group_tensors.map(|tensor| (group, tensor)));
        };
        for group in [
            TensorGroup::Constant,
            TensorGroup::Input,
            TensorGroup::InputDep,
            TensorGroup::TimeDep,
            TensorGroup::State,
            TensorGroup::StateDot,
            TensorGroup::StateDep,
            TensorGroup::StateDepPostF,
            TensorGroup::DStateDep,
            TensorGroup::Result,
        ] {
            match group {
                TensorGroup::Input => add(group, &mut model.input().into_iter()),
                TensorGroup::State => add(group, &mut std::iter::once(model.state())),
                TensorGroup::StateDot => add(group, &mut model.state_dot().into_iter()),
                TensorGroup::Result => {
                    add(group, &mut model.lhs().into_iter());
                    add(group, &mut std::iter::once(model.rhs()));
                    add(group, &mut model.out().into_iter());
                    add(group, &mut model.reset().into_iter());
                    add(group, &mut model.stop().into_iter());
                }
                _ => add(group, &mut group.defns(model).iter()),
            }
        }

        // An expression can read a tensor by its name, or by the name of one of its blocks. Different
        // tensors can use the same block name, then a read of this name is a read of all of them.
        // The second value is the index of the block, if the name is the name of a block.
        let mut defined: HashMap<&str, Vec<(usize, Option<usize>)>> = HashMap::new();
        let mut nodes = Vec::with_capacity(tensors.len());
        for (index, &(group, tensor)) in tensors.iter().enumerate() {
            let mut reads: BTreeMap<usize, ReadAccess> = BTreeMap::new();
            for block in tensor.elmts() {
                let mut block_reads = Vec::new();
                collect_reads(block.expr(), block, &mut block_reads);
                for (name, read) in block_reads {
                    let sources = defined.get(name).map_or(&[][..], Vec::as_slice);
                    for &(source, source_block) in sources {
                        let access = match &read {
                            Some(read) if sources.len() == 1 => {
                                read_access(block, read, tensors[source].1, source_block)
                            }
                            _ => ReadAccess::Other,
                        };
                        let entry = reads.entry(source).or_insert(access);
                        if access == ReadAccess::Other {
                            *entry = access;
                        }
                    }
                }
            }
            nodes.push(TensorNode {
                name: tensor.name().to_string(),
                group,
                reads: reads
                    .into_iter()
                    .map(|(node, access)| TensorRead { node, access })
                    .collect(),
            });

            defined
                .entry(tensor.name())
                .or_default()
                .push((index, None));
            for (i, block) in tensor.elmts().iter().enumerate() {
                if let Some(name) = block.name() {
                    defined.entry(name).or_default().push((index, Some(i)));
                }
            }
        }
        Self { nodes }
    }

    pub fn nodes(&self) -> &[TensorNode] {
        &self.nodes
    }

    /// Divides the tensors of a group into stages, as indices into [Self::nodes]. A tensor reads
    /// only tensors of earlier stages, or of other groups. Thus, the tensors of one stage can be
    /// calculated at the same time.
    pub fn stages(&self, group: TensorGroup) -> Vec<Vec<usize>> {
        self.divide(&self.group_nodes(group), |_| true)
    }

    /// Divides tensors into stages, but keeps a tensor in the stage of the tensors that it reads if
    /// the access is [ReadAccess::SameIteration]. `nodes` are indices into [Self::nodes], in
    /// increasing order. Reads of tensors that are not in `nodes` have no effect.
    ///
    /// The tensors of one stage are in the order of their definition. A thread must calculate its
    /// iteration of all of them in this order, but no barrier is necessary between them.
    pub fn merged_stages(&self, nodes: &[usize]) -> Vec<Vec<usize>> {
        self.divide(nodes, |access| access == ReadAccess::Other)
    }

    fn group_nodes(&self, group: TensorGroup) -> Vec<usize> {
        (0..self.nodes.len())
            .filter(|&i| self.nodes[i].group == group)
            .collect()
    }

    /// Divides `nodes` into stages. A read moves a tensor to the next stage only if `is_barrier` is
    /// true for its access.
    fn divide(&self, nodes: &[usize], is_barrier: impl Fn(ReadAccess) -> bool) -> Vec<Vec<usize>> {
        debug_assert!(nodes.windows(2).all(|w| w[0] < w[1]));
        let mut stage_of: HashMap<usize, usize> = HashMap::new();
        let mut stages: Vec<Vec<usize>> = Vec::new();
        for &index in nodes {
            let stage = self.nodes[index]
                .reads
                .iter()
                .filter_map(|read| {
                    let stage = stage_of.get(&read.node)?;
                    Some(stage + usize::from(is_barrier(read.access)))
                })
                .max()
                .unwrap_or(0);
            stage_of.insert(index, stage);
            if stage == stages.len() {
                stages.push(Vec::new());
            }
            stages[stage].push(index);
        }
        stages
    }

    /// The merged stages of all the tensors of a group, as positions in the group, not as indices
    /// into [Self::nodes].
    pub fn merged_stage_positions(&self, group: TensorGroup) -> Vec<Vec<usize>> {
        let mut stages = self.merged_stages(&self.group_nodes(group));
        // the nodes of a group are contiguous
        let first = self.nodes.iter().position(|node| node.group == group);
        for index in stages.iter_mut().flatten() {
            *index -= first.unwrap();
        }
        stages
    }
}

impl fmt::Display for TensorDepGraph {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for group in TensorGroup::DEFINITIONS {
            let stages = self.stages(group);
            writeln!(
                f,
                "{group:?}: {} tensors, {} stages, largest stage {}, {} merged stages",
                stages.iter().map(Vec::len).sum::<usize>(),
                stages.len(),
                stages.iter().map(Vec::len).max().unwrap_or(0),
                self.merged_stages(&self.group_nodes(group)).len(),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::ThreadPartition;
    use super::*;
    use crate::parser::parse_ds_string;

    fn model_text(defns: &str) -> String {
        format!(
            "
            in_i {{ p = 1 }}
            u_i {{ x = 1, y = 2 }}
            {defns}
            F_i {{ x, y }}
            "
        )
    }

    fn graph(defns: &str) -> TensorDepGraph {
        let text = model_text(defns);
        let model = parse_ds_string(&text).unwrap();
        let model = DiscreteModel::build("dep_graph", &model)
            .unwrap_or_else(|e| panic!("{}", e.as_error_message(&text)));
        TensorDepGraph::new(&model)
    }

    fn names(graph: &TensorDepGraph, indices: &[usize]) -> Vec<String> {
        indices
            .iter()
            .map(|&i| graph.nodes()[i].name().to_string())
            .collect()
    }

    fn reads(graph: &TensorDepGraph, name: &str) -> Vec<String> {
        let node = graph.nodes().iter().find(|n| n.name() == name).unwrap();
        let nodes: Vec<usize> = node.reads().iter().map(|read| read.node).collect();
        names(graph, &nodes)
    }

    /// The access of the read of `source` in tensor `name`
    fn access(graph: &TensorDepGraph, name: &str, source: &str) -> ReadAccess {
        let node = graph.nodes().iter().find(|n| n.name() == name).unwrap();
        let mut reads = node.reads().iter();
        reads
            .find(|read| graph.nodes()[read.node].name() == source)
            .unwrap()
            .access
    }

    fn merged(graph: &TensorDepGraph, group: TensorGroup) -> Vec<Vec<String>> {
        let stages = graph.merged_stages(&graph.group_nodes(group));
        stages.iter().map(|stage| names(graph, stage)).collect()
    }

    fn stages(graph: &TensorDepGraph, group: TensorGroup) -> Vec<Vec<String>> {
        let stages = graph.stages(group);
        stages.iter().map(|stage| names(graph, stage)).collect()
    }

    #[test]
    fn independent_tensors_share_a_stage() {
        let g = graph("a_i { 2 * u_i } b_i { 3 * u_i }");
        assert_eq!(stages(&g, TensorGroup::StateDep), [["a", "b"]]);
        assert!(g.stages(TensorGroup::TimeDep).is_empty());
    }

    #[test]
    fn chain_has_a_stage_for_each_tensor() {
        let g = graph("a_i { 2 * u_i } b_i { 3 * a_i } c_i { a_i + b_i }");
        assert_eq!(stages(&g, TensorGroup::StateDep), [["a"], ["b"], ["c"]]);
        assert_eq!(reads(&g, "c"), ["a", "b"]);
    }

    #[test]
    fn diamond_has_two_tensors_in_the_middle_stage() {
        let g = graph("a_i { 2 * u_i } b_i { 3 * a_i } c_i { 4 * a_i } d_i { b_i + c_i }");
        assert_eq!(
            stages(&g, TensorGroup::StateDep),
            [vec!["a"], vec!["b", "c"], vec!["d"]]
        );
    }

    #[test]
    fn merged_stage_positions_index_the_group() {
        let g = graph("k { 2 } a { k * x } b_i { a * u_i } c_i { 4 * u_i } d_i { 3 * b_i }");
        assert_eq!(g.merged_stage_positions(TensorGroup::Constant), [[0]]);
        assert_eq!(
            g.merged_stage_positions(TensorGroup::StateDep),
            [vec![0, 2], vec![1, 3]]
        );
        assert!(g.merged_stage_positions(TensorGroup::TimeDep).is_empty());
    }

    #[test]
    fn read_by_block_name() {
        let g = graph("a_i { q = 2 * x, 3 * y } b { q * p }");
        assert_eq!(reads(&g, "a"), ["u"]);
        assert_eq!(reads(&g, "b"), ["in", "a"]);
        assert_eq!(stages(&g, TensorGroup::StateDep), [["a"], ["b"]]);
        assert_eq!(reads(&g, "F"), ["u"]);
    }

    #[test]
    fn read_of_other_group_does_not_add_a_stage() {
        let g = graph("k { 2 } a { t * k } b_i { a * u_i } c_i { p * u_i }");
        assert_eq!(reads(&g, "b"), ["a", "u"]);
        assert_eq!(stages(&g, TensorGroup::Constant), [["k"]]);
        assert_eq!(stages(&g, TensorGroup::TimeDep), [["a"]]);
        assert_eq!(stages(&g, TensorGroup::StateDep), [["b", "c"]]);
    }

    #[test]
    fn read_with_index_expression() {
        let g = graph("a_i { x * y, x + y } b { a_i[N] }");
        assert_eq!(reads(&g, "b"), ["a"]);
        assert_eq!(stages(&g, TensorGroup::StateDep), [["a"], ["b"]]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn reads_agree_with_dependents() {
        let text = std::fs::read_to_string("benches/pybamm_dfn.diffsl").unwrap();
        let model = parse_ds_string(&text).unwrap();
        let model = DiscreteModel::build("pybamm_dfn", &model).unwrap();
        for tensor in TensorGroup::DEFINITIONS.map(|g| g.defns(&model)).concat() {
            for block in tensor.elmts() {
                let mut reads = Vec::new();
                collect_reads(block.expr(), block, &mut reads);
                let names: std::collections::HashSet<&str> =
                    reads.into_iter().map(|(name, _)| name).collect();
                assert_eq!(names, block.expr().get_dependents());
            }
        }
    }

    #[test]
    fn thread_partition_of_each_type_of_block() {
        use ThreadPartition::{FirstThread, Split};
        let sparse = "A_ij { (0,0): 1, (1,0): 2, (1,1): 3 } k_i { (0): 1, (3): 2 }";
        let dense = "D_ij { (0:3,0:2): 1 } e_i { (0:4): 1 }";
        for (defn, expected) in [
            ("a { 2 * x }", FirstThread { n: 1 }),
            ("a { t * u_i * u_i }", FirstThread { n: 2 }),
            ("a { t * k_i * e_i }", FirstThread { n: 1 }),
            ("a_i { 2 * u_i }", Split { n: 2 }),
            ("a_i { (0:5): t }", Split { n: 1 }),
            ("a_i { D_ij * u_j }", Split { n: 3 }),
            ("a_i { A_ij * u_j }", Split { n: 2 }),
            ("a_i { t * k_i }", Split { n: 2 }),
            ("a_ij { t * A_ij }", Split { n: 3 }),
            ("a_ij { (0..4,0..4): t }", Split { n: 1 }),
        ] {
            let text = format!("{sparse} {dense} {defn}");
            let model = model_text(&text);
            let model = parse_ds_string(&model).unwrap();
            let model = DiscreteModel::build("partition", &model).unwrap();
            let tensors = TensorGroup::DEFINITIONS.map(|g| g.defns(&model)).concat();
            let a = tensors.iter().find(|t| t.name() == "a").unwrap();
            assert_eq!(a.elmts()[0].thread_partition(), expected, "{defn}");
        }
    }

    /// `b` reads `a` with this access
    fn check_access(defns: &str, expected: ReadAccess) {
        assert_eq!(access(&graph(defns), "b", "a"), expected, "{defns}");
    }

    #[test]
    fn same_iteration_reads() {
        for defns in [
            "a_i { 2 * u_i } b_i { 3 * a_i }",
            "a_i { 2 * u_i } b_i { sin(-a_i) + pow(a_i, 2) }",
            "a_i { 2 * u_i } b_i { piecewise(a_i, 2 * a_i, 3) }",
            "a { 2 * x } b { 3 * a }",
            // the blocks have the same start and length
            "a_i { 2 * u_i, 3 * u_i } b_i { a_i[0:2] }",
            "a_i { 2 * u_i, 3 * u_i } b_i { a_i[2:4], a_i[0:2] }",
            "a_i { q = 2 * u_i, r = 3 * u_i } b_i { r_i, q_i }",
            // output row of a matrix product, and read of its result
            "A_ij { (0,0): 1, (1,0): 2, (1,1): 3 } a_i { 2 * u_i } b_i { A_ij * u_j * a_i }",
            "A_ij { (0,0): 1, (1,0): 2, (1,1): 3 } a_i { A_ij * u_j } b_i { 2 * a_i }",
            "A_ij { (0:2,0:2): 1 } a_i { A_ij * u_j } b_i { 2 * a_i }",
            "A_ij { (0..2,0..2): 1 } a_i { A_ij * u_j } b_i { 2 * a_i }",
            // argument of interp1d
            "k_i { 0, 1, 2 } a_i { 2 * u_i } b_i { interp1d(k_i, k_i, a_i) }",
        ] {
            check_access(defns, ReadAccess::SameIteration);
        }
    }

    #[test]
    fn other_reads() {
        for defns in [
            // contraction index
            "A_ij { (0,0): 1, (1,0): 2, (1,1): 3 } a_i { 2 * u_i } b_i { A_ij * a_j }",
            // the slice does not agree with a block
            "a_i { 2 * u_i, 3 * u_i } b_i { a_i[1:3] }",
            "a_i { x, y, 2 * x } b_i { a_i[0:2] }",
            // a second block of a overlaps the first
            "k_i { (0:4): 1 } a_i { (0:4): x * k_i, (2:4): 3 } b_i { a_i }",
            // the block of a is longer, so its threads have different ranges
            "k_i { 1, 2, 3 } a_i { x * k_i } b_i { a_i[0:2] }",
            "a_i { 2 * u_i, 3 * u_i } b_i { 2 * a_i }",
            // broadcast, single element, and sum
            "a { 2 * x } b_i { a * u_i }",
            "a_i { 2 * u_i } b { a_i[1] }",
            "a_i { 2 * u_i } b { a_i[N] }",
            "a { u_i * u_i } b { 2 * a }",
            "a_i { 2 * u_i } b { a_i * u_i }",
            // one block of a is a broadcast
            "a_i { (0:2): 2 * x } b_i { 3 * a_i }",
            // matrices
            "A_ij { (0,0): 1, (1,1): 3 } a_ij { x * A_ij } b_ij { 2 * a_ij }",
            // tables of interp1d
            "a_i { 0, 1, 2 } b_i { interp1d(a_i, a_i, u_i) }",
            // one of the reads is not of the same iteration
            "a_i { 2 * u_i, 3 * u_i } b_i { a_i[0:2] + a_i[1:3] }",
        ] {
            check_access(defns, ReadAccess::Other);
        }
    }

    #[test]
    fn chain_and_diamond_merge_into_one_stage() {
        let g = graph("a_i { 2 * u_i } b_i { 3 * a_i } c_i { 4 * a_i } d_i { b_i + c_i }");
        assert_eq!(merged(&g, TensorGroup::StateDep), [["a", "b", "c", "d"]]);
        assert_eq!(g.stages(TensorGroup::StateDep).len(), 3);
    }

    #[test]
    fn matrix_product_starts_a_merged_stage() {
        let g = graph(
            "A_ij { (0,0): 1, (1,0): 2, (1,1): 3 }
            a_i { 2 * u_i } b_i { 3 * a_i } c_i { A_ij * b_j } d_i { c_i + a_i } e_i { 5 * u_i }",
        );
        assert_eq!(
            merged(&g, TensorGroup::StateDep),
            [vec!["a", "b", "e"], vec!["c", "d"]]
        );
    }
}
