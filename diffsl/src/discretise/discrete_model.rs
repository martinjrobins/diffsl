use anyhow::Result;
use core::panic;
use log::info;
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::vec;

use itertools::chain;

use crate::ast;
use crate::ast::Ast;
use crate::ast::AstKind;
use crate::ast::Indice;
use crate::ast::StringSpan;
use crate::continuous::ModelInfo;
use crate::continuous::Variable;
use crate::discretise::layout::NonZero;

use super::read_sparse_tensor;
use super::Env;
use super::Index;
use super::Layout;
use super::Shape;
use super::Tensor;
use super::TensorBlock;
use super::TensorType;
use super::ValidationError;
use super::ValidationErrors;

#[derive(Debug)]
// M(t, u_dot) = F(t, u)
pub struct DiscreteModel<'s> {
    name: &'s str,
    lhs: Option<Tensor<'s>>,
    rhs: Tensor<'s>,
    out: Option<Tensor<'s>>,
    constant_defns: Vec<Tensor<'s>>,
    input_dep_defns: Vec<Tensor<'s>>,
    time_dep_defns: Vec<Tensor<'s>>,
    state_dep_defns: Vec<Tensor<'s>>,
    state_dep_post_f_defns: Vec<Tensor<'s>>,
    dstate_dep_defns: Vec<Tensor<'s>>,
    input: Option<Tensor<'s>>,
    state: Tensor<'s>,
    state_dot: Option<Tensor<'s>>,
    is_algebraic: Vec<bool>,
    reset: Option<Tensor<'s>>,
    stop: Option<Tensor<'s>>,
    state0_input_deps: Vec<(usize, usize)>,
    dstate0_input_deps: Vec<(usize, usize)>,
    rhs_state_deps: Vec<(usize, usize)>,
    rhs_input_deps: Vec<(usize, usize)>,
    out_input_deps: Vec<(usize, usize)>,
    out_state_deps: Vec<(usize, usize)>,
    mass_state_deps: Vec<(usize, usize)>,
    mass_input_deps: Vec<(usize, usize)>,
    reset_state_deps: Vec<(usize, usize)>,
    reset_input_deps: Vec<(usize, usize)>,
    stop_state_deps: Vec<(usize, usize)>,
    stop_input_deps: Vec<(usize, usize)>,
}

impl fmt::Display for DiscreteModel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if let Some(input) = &self.input {
            writeln!(f, "{input}")?;
        }
        for defn in &self.constant_defns {
            writeln!(f, "{defn}")?;
        }
        for defn in &self.input_dep_defns {
            writeln!(f, "{defn}")?;
        }
        for defn in &self.time_dep_defns {
            writeln!(f, "{defn}")?;
        }
        writeln!(f, "{}", self.state)?;
        if let Some(state_dot) = &self.state_dot {
            writeln!(f, "{state_dot}")?;
        }
        for defn in &self.state_dep_defns {
            writeln!(f, "{defn}")?;
        }
        if let Some(lhs) = &self.lhs {
            writeln!(f, "{lhs}")?;
        }
        writeln!(f, "{}", self.rhs)?;
        for defn in &self.state_dep_post_f_defns {
            writeln!(f, "{defn}")?;
        }
        if let Some(reset) = &self.reset {
            writeln!(f, "{reset}")?;
        }
        if let Some(stop) = &self.stop {
            writeln!(f, "{stop}")?;
        }
        if let Some(out) = &self.out {
            writeln!(f, "{out}")?;
        }
        Ok(())
    }
}

type VecVariable<'s> = Vec<Rc<RefCell<Variable<'s>>>>;

impl<'s> DiscreteModel<'s> {
    pub fn new(name: &'s str) -> Self {
        Self {
            name,
            lhs: None,
            rhs: Tensor::new_empty("F"),
            out: None,
            constant_defns: Vec::new(),
            input_dep_defns: Vec::new(),
            time_dep_defns: Vec::new(),
            state_dep_defns: Vec::new(),
            state_dep_post_f_defns: Vec::new(),
            dstate_dep_defns: Vec::new(),
            input: None,
            state: Tensor::new_empty("u"),
            state_dot: None,
            is_algebraic: Vec::new(),
            reset: None,
            stop: None,
            state0_input_deps: Vec::new(),
            dstate0_input_deps: Vec::new(),
            rhs_input_deps: Vec::new(),
            rhs_state_deps: Vec::new(),
            out_input_deps: Vec::new(),
            out_state_deps: Vec::new(),
            mass_state_deps: Vec::new(),
            mass_input_deps: Vec::new(),
            reset_state_deps: Vec::new(),
            reset_input_deps: Vec::new(),
            stop_state_deps: Vec::new(),
            stop_input_deps: Vec::new(),
        }
    }

    fn build_array(
        array: &ast::Tensor<'s>,
        env: &mut Env,
        tensor_type: TensorType,
    ) -> Option<Tensor<'s>> {
        let rank = array.indices().len();
        let reserved_names = [
            "u0",
            "t",
            "N",
            "data",
            "root",
            "thread_id",
            "thread_dim",
            "rr",
            "states",
            "inputs",
            "outputs",
            "has_mass",
            "indices",
            "model_index",
        ];
        if reserved_names.contains(&array.name()) {
            let span = env.current_span().to_owned();
            env.errs_mut().push(ValidationError::new(
                format!("{} is a reserved name", array.name()),
                span,
            ));
            return None;
        }
        let mut elmts = Vec::new();
        let mut start = Index::zeros(rank);
        let mut has_sparse_import = false;
        let nerrs = env.errs().len();
        if rank == 0 && array.elmts().len() > 1 {
            env.errs_mut().push(ValidationError::new(
                "cannot have more than one element in a scalar".to_string(),
                array.elmts()[1].span,
            ));
        }
        for a in array.elmts() {
            match &a.kind {
                AstKind::TensorElmt(te) => {
                    if te.expr.kind.as_sparse_import().is_some() {
                        has_sparse_import = true;
                        if let Some(block) = Self::build_sparse_import_block(array, te, env) {
                            elmts.push(block);
                        }
                        continue;
                    }
                    if let Some((expr_layout, mut elmt_layout)) =
                        env.get_layout_tensor_elmt(te, array.indices())
                    {
                        if rank == 0 && elmt_layout.rank() == 1 && elmt_layout.shape()[0] > 1 {
                            env.errs_mut().push(ValidationError::new(
                                format!("cannot assign an expression with rank > 1 to a scalar, rhs has shape {}", elmt_layout.shape()),
                                a.span,
                            ));
                        }
                        let (name, expr) = if let AstKind::Assignment(a) = &te.expr.kind {
                            (Some(String::from(a.name)), a.expr.clone())
                        } else {
                            (None, te.expr.clone())
                        };

                        // if the tensor indices indicates a start, use this, otherwise increment by the shape
                        if let Some(elmt_indices) = te.indices.as_ref() {
                            let given_indices_ast = &elmt_indices.kind.as_vector().unwrap().data;
                            let given_indices: Vec<&Indice> = given_indices_ast
                                .iter()
                                .map(|i| i.kind.as_indice().unwrap())
                                .collect();
                            start = Index::from_vec(
                                given_indices
                                    .into_iter()
                                    .map(|i| i.first.kind.as_integer().unwrap())
                                    .collect::<Vec<i64>>(),
                            )
                        }
                        let zero_axis_shape = if elmt_layout.rank() == 0 {
                            1
                        } else {
                            i64::try_from(elmt_layout.shape()[0]).unwrap()
                        };

                        if reserved_names
                            .contains(&name.as_ref().unwrap_or(&"".to_string()).as_str())
                        {
                            let span = env.current_span().to_owned();
                            env.errs_mut().push(ValidationError::new(
                                format!("{} is a reserved name", name.as_ref().unwrap()),
                                span,
                            ));
                        }

                        elmt_layout.add_tensor_dependencies(
                            tensor_type,
                            *start.get(0).unwrap_or(&0),
                            env,
                        );

                        // make sure arc layouts are unique
                        // TODO: if we always use arc layout for the recursion, we can reuse existing ones
                        // much more efficiently rather than creating new ones all the time
                        let elmt_layout = env.new_layout_ptr(elmt_layout);
                        let expr_layout = env.new_layout_ptr(expr_layout);

                        elmts.push(TensorBlock::new(
                            name,
                            start.clone(),
                            array.indices().to_vec(),
                            elmt_layout,
                            expr_layout,
                            *expr,
                        ));

                        // increment start index
                        if !start.is_empty() {
                            start[0] += zero_axis_shape;
                        }
                    }
                }
                _ => unreachable!("unexpected expression in tensor definition"),
            }
        }
        // create tensor
        if elmts.is_empty() {
            let span = env.current_span().to_owned();
            env.errs_mut().push(ValidationError::new(
                format!("tensor {} has no elements", array.name()),
                span,
            ));
            None
        } else {
            // todo: if we always use arc layout for the recursion, we can reuse existing ones
            match Layout::concatenate(&elmts, rank) {
                Ok(layout) => {
                    let layout = env.new_layout_ptr(layout);
                    // if sparse, filter out zero elements
                    let elmts = if layout.is_sparse() {
                        elmts
                            .into_iter()
                            .filter(|e| !matches!(e.expr().kind, AstKind::Number(0.0)))
                            .collect::<Vec<_>>()
                    } else {
                        elmts
                    };
                    let tensor = Tensor::new(array.name(), elmts, layout, array.indices().to_vec());

                    //check that the number of indices matches the rank
                    assert_eq!(tensor.rank(), tensor.indices().len());
                    if nerrs == env.errs().len() {
                        env.push_var(&tensor);
                        if has_sparse_import {
                            if let Some(env_entry) = env.get(tensor.name()) {
                                if !env_entry.is_constant() {
                                    let span = env.current_span();
                                    env.errs_mut().push(ValidationError::new(
                                        format!(
                                            "read(...) imports can only define compile-time constant tensors, but '{}' is not constant",
                                            tensor.name()
                                        ),
                                        span,
                                    ));
                                }
                            }
                        }
                        for block in tensor.elmts().iter() {
                            if let Some(_name) = block.name() {
                                env.push_var_blk(&tensor, block);
                            }
                        }
                    }
                    info!("Built tensor: {}", tensor);
                    Some(tensor)
                }
                Err(e) => {
                    let span = env.current_span().to_owned();
                    env.errs_mut()
                        .push(ValidationError::new(format!("{e}"), span));
                    None
                }
            }
        }
    }

    fn build_sparse_import_block(
        array: &ast::Tensor<'s>,
        elmt: &ast::TensorElmt<'s>,
        env: &mut Env,
    ) -> Option<TensorBlock<'s>> {
        let import = elmt.expr.kind.as_sparse_import().unwrap();
        let Some(elmt_indices) = elmt.indices.as_ref() else {
            env.errs_mut().push(ValidationError::new(
                "read(...) imports require explicit ':' ranges on every tensor axis".to_string(),
                elmt.expr.span,
            ));
            return None;
        };
        let given_indices_ast = &elmt_indices.kind.as_vector().unwrap().data;
        let given_indices: Vec<&Indice> = given_indices_ast
            .iter()
            .map(|i| i.kind.as_indice().unwrap())
            .collect();
        if given_indices.len() != array.indices().len() {
            env.errs_mut().push(ValidationError::new(
                format!(
                    "number of dimensions of tensor element ({}) does not match number of dimensions of tensor ({})",
                    given_indices.len(),
                    array.indices().len()
                ),
                elmt_indices.span,
            ));
            return None;
        }

        let mut start = Vec::with_capacity(given_indices.len());
        let mut shape = Vec::with_capacity(given_indices.len());
        for (axis, indice) in given_indices.iter().enumerate() {
            if indice.sep != Some(":") || indice.last.is_none() {
                env.errs_mut().push(ValidationError::new(
                    "read(...) imports require explicit ':' ranges on every tensor axis"
                        .to_string(),
                    given_indices_ast[axis].span,
                ));
                return None;
            }
            let first = indice.first.kind.as_integer().unwrap();
            let last = indice.last.as_ref().unwrap().kind.as_integer().unwrap();
            if last <= first {
                env.errs_mut().push(ValidationError::new(
                    "read(...) range end must be greater than range start".to_string(),
                    given_indices_ast[axis].span,
                ));
                return None;
            }
            start.push(first);
            shape.push(usize::try_from(last - first).unwrap());
        }

        let shape = Shape::from_vec(shape);
        let layout = match read_sparse_tensor(import.path, &shape) {
            Ok(layout) => layout,
            Err(e) => {
                env.errs_mut().push(ValidationError::new(
                    format!("failed to import sparse tensor '{}': {e}", import.path),
                    elmt.expr.span,
                ));
                return None;
            }
        };
        // Do not intern imported layouts: two files can share a sparsity pattern but carry
        // different values.
        let layout = super::ArcLayout::new(layout);
        Some(TensorBlock::new_sparse_import(
            Index::from_vec(start),
            array.indices().to_vec(),
            layout,
            *elmt.expr.clone(),
        ))
    }

    fn check_match(tensor1: &Tensor, tensor2: &Tensor, span: Option<StringSpan>, env: &mut Env) {
        // check shapes
        if tensor1.shape() != tensor2.shape() {
            env.errs_mut().push(ValidationError::new(
                format!(
                    "{} and {} must have the same shape, but {} has shape {} and {} has shape {}",
                    tensor1.name(),
                    tensor2.name(),
                    tensor1.name(),
                    tensor1.shape(),
                    tensor2.name(),
                    tensor2.shape()
                ),
                span,
            ));
        }
    }

    fn check_function_args_in_expr(expr: &Ast, env: &mut Env) {
        match &expr.kind {
            AstKind::Call(call) => {
                if let Err(msg) =
                    crate::execution::functions::check_function_args(call.fn_name, call.args.len())
                {
                    env.errs_mut().push(ValidationError::new(msg, expr.span));
                }
                for arg in &call.args {
                    Self::check_function_args_in_expr(arg, env);
                }
            }
            AstKind::CallArg(arg) => Self::check_function_args_in_expr(&arg.expression, env),
            AstKind::Binop(binop) => {
                Self::check_function_args_in_expr(&binop.left, env);
                Self::check_function_args_in_expr(&binop.right, env);
            }
            AstKind::Monop(monop) => Self::check_function_args_in_expr(&monop.child, env),
            AstKind::Assignment(a) => Self::check_function_args_in_expr(&a.expr, env),
            _ => {}
        }
    }

    pub fn build(name: &'s str, model: &'s ast::DsModel) -> Result<Self, ValidationErrors> {
        let mut env = Env::new();
        if model.has_inputs {
            env.errs_mut().push(ValidationError::new(
                "input list is no longer supported, define the 'in' tensor instead, e.g. \n\
                \t in { input1 = 0, input2 = 0 }"
                    .to_string(),
                None,
            ));
        }
        let mut ret = Self::new(name);
        let mut read_state = false;
        let mut span_f = None;
        let mut span_m = None;
        let mut span_reset = None;
        let mut seen_f = false;
        for tensor_ast in model.tensors.iter() {
            env.set_current_span(tensor_ast.span);
            match tensor_ast.kind.as_array() {
                None => env.errs_mut().push(ValidationError::new(
                    "not an array".to_string(),
                    tensor_ast.span,
                )),
                Some(tensor) => {
                    let span = tensor_ast.span;
                    // if env has a tensor with the same name, error
                    if env.get(tensor.name()).is_some() {
                        env.errs_mut().push(ValidationError::new(
                            format!("{} is already defined", tensor.name()),
                            span,
                        ));
                    }
                    match tensor.name() {
                        "u" => {
                            read_state = true;
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::State)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "state 'u' must have a dense layout".to_string(),
                                        span,
                                    ));
                                }
                                ret.state = built;
                            }

                            if ret.state.rank() > 1 {
                                env.errs_mut().push(ValidationError::new(
                                    "u must be a scalar or 1D vector".to_string(),
                                    span,
                                ));
                            }
                        }
                        "dudt" => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::StateDot)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "state derivative 'dudt' must have a dense layout"
                                            .to_string(),
                                        span,
                                    ));
                                }
                                ret.state_dot = Some(built);
                            }
                            if ret.state.rank() > 1 {
                                env.errs_mut().push(ValidationError::new(
                                    "dudt must be a scalar or 1D vector".to_string(),
                                    span,
                                ));
                            }
                        }
                        "F" => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::Other)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "RHS 'F' must have a dense layout".to_string(),
                                        span,
                                    ));
                                }
                                span_f = Some(span);
                                ret.rhs = built;
                            }
                            seen_f = true;
                            // check that F is not dstatedt dependent and only depends on u
                            if let Some(f) = env.get("F") {
                                if f.is_dstatedt_dependent() {
                                    env.errs_mut().push(ValidationError::new(
                                        "F must not be dependent on dudt".to_string(),
                                        span,
                                    ));
                                }
                            }
                        }
                        "M" => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::Other)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "LHS 'M' must have a dense layout".to_string(),
                                        span,
                                    ));
                                }
                                span_m = Some(span);
                                ret.lhs = Some(built);
                            }

                            // check that M is not state dependent and only depends on dudt
                            if let Some(m) = env.get("M") {
                                if m.is_state_dependent() {
                                    env.errs_mut().push(ValidationError::new(
                                        "M must not be dependent on u".to_string(),
                                        span,
                                    ));
                                }
                            }
                        }
                        "reset" => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::Other)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "reset must have a dense layout".to_string(),
                                        span,
                                    ));
                                }
                                span_reset = Some(span);
                                ret.reset = Some(built);
                            }

                            if let Some(reset) = env.get("reset") {
                                if reset.is_dstatedt_dependent() {
                                    env.errs_mut().push(ValidationError::new(
                                        "reset must not be dependent on dudt".to_string(),
                                        tensor_ast.span,
                                    ));
                                }
                            }
                        }
                        "stop" => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::Other)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "stop must have a dense layout".to_string(),
                                        span,
                                    ));
                                }
                                ret.stop = Some(built);
                            }
                            // check that stop is not dependent on dudt
                            if let Some(stop) = env.get("stop") {
                                if stop.is_dstatedt_dependent() {
                                    env.errs_mut().push(ValidationError::new(
                                        "stop must not be dependent on dudt".to_string(),
                                        tensor_ast.span,
                                    ));
                                }
                            }
                        }
                        "out" => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::Other)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "output 'out' must have a dense layout".to_string(),
                                        span,
                                    ));
                                }
                                if built.rank() > 1 {
                                    env.errs_mut().push(ValidationError::new(
                                        "output shape must be a scalar or 1D vector".to_string(),
                                        tensor_ast.span,
                                    ));
                                }
                                ret.out = Some(built);
                            }
                            // check that out is not dependent on dudt
                            if let Some(out) = env.get("out") {
                                if out.is_dstatedt_dependent() {
                                    env.errs_mut().push(ValidationError::new(
                                        "out must not be dependent on dudt".to_string(),
                                        tensor_ast.span,
                                    ));
                                }
                            }
                        }
                        "in" => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::Input)
                            {
                                if !built.is_dense() {
                                    env.errs_mut().push(ValidationError::new(
                                        "input 'in' must have a dense layout".to_string(),
                                        span,
                                    ));
                                }
                                ret.input = Some(built);
                            }
                            if ret.state.rank() > 1 {
                                env.errs_mut().push(ValidationError::new(
                                    "in must be a scalar or 1D vector".to_string(),
                                    span,
                                ));
                            }
                        }

                        _name => {
                            if let Some(built) =
                                Self::build_array(tensor, &mut env, TensorType::Other)
                            {
                                if let Some(env_entry) = env.get(built.name()) {
                                    let dependent_on_state = env_entry.is_state_dependent();
                                    let dependent_on_time = env_entry.is_time_dependent();
                                    let dependent_on_dudt = env_entry.is_dstatedt_dependent();
                                    let dependent_on_input = env_entry.is_input_dependent();
                                    let dependent_on_model = env_entry.is_model_dependent();
                                    if !dependent_on_time
                                        && !dependent_on_input
                                        && !dependent_on_model
                                    {
                                        ret.constant_defns.push(built);
                                    } else if !dependent_on_time {
                                        ret.input_dep_defns.push(built);
                                    } else if !dependent_on_state && !dependent_on_dudt {
                                        ret.time_dep_defns.push(built);
                                    } else if dependent_on_state {
                                        if seen_f {
                                            ret.state_dep_post_f_defns.push(built);
                                        } else {
                                            ret.state_dep_defns.push(built);
                                        }
                                    } else if dependent_on_dudt {
                                        ret.dstate_dep_defns.push(built);
                                    } else {
                                        panic!("all the cases should be covered")
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // set is_algebraic for every state based on equations
        if let (Some(state_dot), Some(lhs)) = (ret.state_dot.as_ref(), ret.lhs.as_ref()) {
            for i in 0..std::cmp::min(
                state_dot.elmts().len(),
                std::cmp::min(lhs.elmts().len(), ret.rhs.elmts().len()),
            ) {
                let sp = &state_dot.elmts()[i];
                let feq = lhs.elmts()[i].expr();
                let geq = ret.rhs.elmts()[i].expr();
                let geq_deps = geq.get_dependents();
                ret.is_algebraic.push(true);
                if let Some(sp_name) = sp.name() {
                    if Some(sp_name) == feq.kind.as_name().map(|n| n.name)
                        && !geq_deps.contains(sp_name)
                    {
                        ret.is_algebraic[i] = false;
                    }
                }
            }
        }

        let span_all = if model.tensors.is_empty() {
            None
        } else {
            Some(StringSpan {
                pos_start: model.tensors.first().unwrap().span.unwrap().pos_start,
                pos_end: model.tensors.last().unwrap().span.unwrap().pos_start,
            })
        };

        // check that we've read all the required arrays
        if !read_state {
            env.errs_mut().push(ValidationError::new(
                "missing 'u' array".to_string(),
                span_all,
            ));
        }
        if span_f.is_none() {
            env.errs_mut().push(ValidationError::new(
                "missing 'F' array".to_string(),
                span_all,
            ));
        }
        if let Some(span) = span_f {
            Self::check_match(&ret.rhs, &ret.state, span, &mut env);
        }
        if let Some(span) = span_m {
            Self::check_match(ret.lhs.as_ref().unwrap(), &ret.state, span, &mut env);
        }
        if let Some(span) = span_reset {
            if let Some(reset) = ret.reset.as_ref() {
                Self::check_match(reset, &ret.state, span, &mut env);
            }
        }
        if ret.reset.is_some() && ret.stop.is_none() {
            env.errs_mut().push(ValidationError::new(
                "reset requires stop to also be defined".to_string(),
                span_reset.flatten(),
            ));
        }

        let map_dep = |deps: &Vec<NonZero>| -> Vec<(usize, usize)> {
            deps.iter()
                .map(|(i, j)| (*i.get(0).unwrap_or(&0) as usize, *j))
                .collect()
        };

        // store the dependencies in the discrete model
        ret.state0_input_deps = map_dep(&env.state0_input_deps);
        ret.dstate0_input_deps = map_dep(&env.dstate0_input_deps);
        ret.rhs_input_deps = map_dep(ret.rhs.layout().input_dependencies());
        ret.rhs_state_deps = map_dep(ret.rhs.layout().state_dependencies());
        ret.out_input_deps = ret
            .out
            .as_ref()
            .map(|o| map_dep(o.layout().input_dependencies()))
            .unwrap_or_default();
        ret.out_state_deps = ret
            .out
            .as_ref()
            .map(|o| map_dep(o.layout().state_dependencies()))
            .unwrap_or_default();
        ret.mass_state_deps = if let Some(lhs) = &ret.lhs {
            map_dep(lhs.layout().state_dependencies())
        } else {
            Vec::new()
        };
        ret.mass_input_deps = if let Some(lhs) = &ret.lhs {
            map_dep(lhs.layout().input_dependencies())
        } else {
            Vec::new()
        };
        ret.reset_state_deps = ret
            .reset
            .as_ref()
            .map(|t| map_dep(t.layout().state_dependencies()))
            .unwrap_or_default();
        ret.reset_input_deps = ret
            .reset
            .as_ref()
            .map(|t| map_dep(t.layout().input_dependencies()))
            .unwrap_or_default();
        ret.stop_state_deps = ret
            .stop
            .as_ref()
            .map(|t| map_dep(t.layout().state_dependencies()))
            .unwrap_or_default();
        ret.stop_input_deps = ret
            .stop
            .as_ref()
            .map(|t| map_dep(t.layout().input_dependencies()))
            .unwrap_or_default();

        // validate function arg counts across all tensors
        for tensor in ret.all_tensors() {
            for blk in tensor.elmts() {
                Self::check_function_args_in_expr(blk.expr(), &mut env);
            }
        }

        if env.errs().is_empty() {
            Ok(ret)
        } else {
            Err(env.errs().to_owned())
        }
    }

    fn state_to_elmt(state_cell: &Rc<RefCell<Variable<'s>>>) -> (TensorBlock<'s>, TensorBlock<'s>) {
        let state = state_cell.as_ref().borrow();
        let ast_eqn = if let Some(eqn) = &state.equation {
            eqn.clone()
        } else {
            panic!("state var should have an equation")
        };
        let (f_astkind, g_astkind) = match ast_eqn.kind {
            AstKind::RateEquation(eqn) => (
                AstKind::new_time_derivative(state.name, vec![]),
                eqn.rhs.kind,
            ),
            AstKind::Equation(eqn) => (
                AstKind::new_num(0.0),
                AstKind::new_binop('-', *eqn.rhs, *eqn.lhs),
            ),
            _ => panic!("equation for state var should be rate eqn or standard eqn"),
        };
        (
            TensorBlock::new_dense_vector(
                None,
                0,
                state.dim,
                Ast {
                    kind: f_astkind,
                    span: ast_eqn.span,
                },
            ),
            TensorBlock::new_dense_vector(
                None,
                0,
                state.dim,
                Ast {
                    kind: g_astkind,
                    span: ast_eqn.span,
                },
            ),
        )
    }
    fn state_to_u0(state_cell: &Rc<RefCell<Variable<'s>>>) -> TensorBlock<'s> {
        let state = state_cell.as_ref().borrow();
        let init = if state.has_initial_condition() {
            state.init_conditions[0].equation.clone()
        } else {
            Ast {
                kind: AstKind::new_num(0.0),
                span: None,
            }
        };
        TensorBlock::new_dense_vector(Some(state.name.to_owned()), 0, state.dim, init)
    }
    fn state_to_dudt0(state_cell: &Rc<RefCell<Variable<'s>>>) -> TensorBlock<'s> {
        let state = state_cell.as_ref().borrow();
        let init = Ast {
            kind: AstKind::new_num(0.0),
            span: None,
        };
        let named_gradient_str = AstKind::new_time_derivative(state.name, vec![])
            .as_named_gradient()
            .unwrap()
            .to_string();
        TensorBlock::new_dense_vector(Some(named_gradient_str), 0, state.dim, init)
    }
    fn dfn_to_array(defn_cell: &Rc<RefCell<Variable<'s>>>) -> Tensor<'s> {
        let defn = defn_cell.as_ref().borrow();
        let tsr_blk = TensorBlock::new_dense_vector(
            None,
            0,
            defn.dim,
            defn.expression.as_ref().unwrap().clone(),
        );
        let layout = tsr_blk.layout().clone();
        Tensor::new(defn.name, vec![tsr_blk], layout, vec!['i'])
    }

    fn state_to_input(input_cells: &[Rc<RefCell<Variable<'s>>>]) -> Option<Tensor<'s>> {
        let elmts = input_cells
            .iter()
            .map(|input_cell| {
                let input = input_cell.as_ref().borrow();
                assert!(input.is_independent());
                assert!(!input.is_time_dependent());
                let expr = if let Some(expr) = &input.expression {
                    expr.clone()
                } else {
                    Ast {
                        kind: AstKind::new_num(0.0),
                        span: None,
                    }
                };
                TensorBlock::new_dense_vector(Some(input.name.to_string()), 0, input.dim, expr)
            })
            .collect::<Vec<_>>();
        if elmts.is_empty() {
            return None;
        }
        let indices = vec!['i'];
        Some(Tensor::new_no_layout("in", elmts, indices))
    }
    fn output_to_elmt(output_cell: &Rc<RefCell<Variable<'s>>>) -> TensorBlock<'s> {
        let output = output_cell.as_ref().borrow();
        let expr = Ast {
            kind: AstKind::new_name(output.name),
            span: if output.is_definition() {
                output.expression.as_ref().unwrap().span
            } else if output.has_equation() {
                output.equation.as_ref().unwrap().span
            } else {
                None
            },
        };
        TensorBlock::new_dense_vector(None, 0, output.dim, expr)
    }
    pub fn from(model: &ModelInfo<'s>) -> DiscreteModel<'s> {
        let (time_varying_unknowns, const_unknowns): (VecVariable, VecVariable) = model
            .unknowns
            .iter()
            .cloned()
            .partition(|var| var.as_ref().borrow().is_time_dependent());

        let states: Vec<Rc<RefCell<Variable>>> = time_varying_unknowns
            .iter()
            .filter(|v| v.as_ref().borrow().is_state())
            .cloned()
            .collect();

        let (state_dep_defns, state_indep_defns): (VecVariable, VecVariable) = model
            .definitions
            .iter()
            .cloned()
            .partition(|v| v.as_ref().borrow().is_dependent_on_state());

        let (time_dep_defns, const_defns): (VecVariable, VecVariable) = state_indep_defns
            .iter()
            .cloned()
            .partition(|v| v.as_ref().borrow().is_time_dependent());

        let mut out_array_elmts: Vec<TensorBlock> =
            chain(time_varying_unknowns.iter(), model.definitions.iter())
                .map(DiscreteModel::output_to_elmt)
                .collect();

        // fix out start indices
        let mut curr_index = 0;
        for elmt in out_array_elmts.iter_mut() {
            elmt.start_mut()[0] = i64::try_from(curr_index).unwrap();
            curr_index += elmt.layout().shape()[0];
        }
        let out_array = Tensor::new_no_layout("out", out_array_elmts, vec!['i']);

        // define u and dtdt
        let mut curr_index = 0;
        let mut init_states: Vec<TensorBlock> = Vec::new();
        let mut init_dudts: Vec<TensorBlock> = Vec::new();
        for state in states.iter() {
            let mut init_state = DiscreteModel::state_to_u0(state);
            let mut init_dudt = DiscreteModel::state_to_dudt0(state);
            init_state.start_mut()[0] = i64::try_from(curr_index).unwrap();
            init_dudt.start_mut()[0] = i64::try_from(curr_index).unwrap();
            curr_index += init_state.layout().shape()[0];
            init_dudts.push(init_dudt);
            init_states.push(init_state);
        }

        let state = Tensor::new_no_layout("u", init_states, vec!['i']);
        let state_dot = Tensor::new_no_layout("dudt", init_dudts, vec!['i']);

        // define F and G
        let mut curr_index = 0;
        let mut m_elmts: Vec<TensorBlock> = Vec::new();
        let mut f_elmts: Vec<TensorBlock> = Vec::new();
        let mut is_algebraic = Vec::new();
        for state in states.iter() {
            let mut elmt = DiscreteModel::state_to_elmt(state);
            elmt.0.start_mut()[0] = i64::try_from(curr_index).unwrap();
            elmt.1.start_mut()[0] = i64::try_from(curr_index).unwrap();
            curr_index += elmt.0.layout().shape()[0];
            m_elmts.push(elmt.0);
            f_elmts.push(elmt.1);
            is_algebraic.push(state.as_ref().borrow().is_algebraic().unwrap());
        }

        let input = DiscreteModel::state_to_input(const_unknowns.as_slice());

        let state_dep_defns = state_dep_defns
            .iter()
            .map(DiscreteModel::dfn_to_array)
            .collect();
        let time_dep_defns = time_dep_defns
            .iter()
            .map(DiscreteModel::dfn_to_array)
            .collect();
        let constant_defns = const_defns
            .iter()
            .map(DiscreteModel::dfn_to_array)
            .collect();
        let lhs = Tensor::new_no_layout("M", m_elmts, vec!['i']);
        let rhs = Tensor::new_no_layout("F", f_elmts, vec!['i']);
        let name = model.name;
        let reset = None;
        let stop = None;
        let dstate_dep_defns = Vec::new();
        let state_dep_post_f_defns = Vec::new();
        DiscreteModel {
            name,
            lhs: Some(lhs),
            rhs,
            input,
            state,
            state_dot: Some(state_dot),
            out: Some(out_array),
            constant_defns,
            input_dep_defns: Vec::new(), // todo: need to implement
            time_dep_defns,
            state_dep_defns,
            state_dep_post_f_defns,
            dstate_dep_defns,
            is_algebraic,
            reset,
            stop,
            state0_input_deps: Vec::new(),
            dstate0_input_deps: Vec::new(),
            rhs_state_deps: Vec::new(),
            rhs_input_deps: Vec::new(),
            out_input_deps: Vec::new(),
            out_state_deps: Vec::new(),
            mass_state_deps: Vec::new(),
            mass_input_deps: Vec::new(),
            reset_state_deps: Vec::new(),
            reset_input_deps: Vec::new(),
            stop_state_deps: Vec::new(),
            stop_input_deps: Vec::new(),
        }
    }

    pub fn input(&self) -> Option<&Tensor<'_>> {
        self.input.as_ref()
    }

    pub fn constant_defns(&self) -> &[Tensor<'_>] {
        self.constant_defns.as_ref()
    }

    pub fn input_dep_defns(&self) -> &[Tensor<'_>] {
        self.input_dep_defns.as_ref()
    }

    pub fn time_dep_defns(&self) -> &[Tensor<'_>] {
        self.time_dep_defns.as_ref()
    }
    pub fn state_dep_defns(&self) -> &[Tensor<'_>] {
        self.state_dep_defns.as_ref()
    }
    pub fn state_dep_post_f_defns(&self) -> &[Tensor<'_>] {
        self.state_dep_post_f_defns.as_ref()
    }

    pub fn dstate_dep_defns(&self) -> &[Tensor<'_>] {
        self.dstate_dep_defns.as_ref()
    }

    /// Estimated operations of the right-hand side: over its blocks, expression elements (each
    /// element of a contraction) times operations per element.
    pub fn rhs_work(&self) -> usize {
        self.time_dep_defns
            .iter()
            .chain(&self.state_dep_defns)
            .chain(std::iter::once(&self.rhs))
            .flat_map(|t| t.elmts())
            .map(|b| b.expr_layout().nnz() * expr_ops(b.expr()).max(1))
            .sum()
    }

    pub fn state(&self) -> &Tensor<'s> {
        &self.state
    }

    pub fn state_dot(&self) -> Option<&Tensor<'s>> {
        self.state_dot.as_ref()
    }

    pub fn out(&self) -> Option<&Tensor<'s>> {
        self.out.as_ref()
    }

    pub fn lhs(&self) -> Option<&Tensor<'s>> {
        self.lhs.as_ref()
    }

    pub fn rhs(&self) -> &Tensor<'s> {
        &self.rhs
    }

    pub fn name(&self) -> &str {
        self.name
    }

    pub fn is_algebraic(&self) -> &[bool] {
        self.is_algebraic.as_ref()
    }

    pub fn stop(&self) -> Option<&Tensor<'_>> {
        self.stop.as_ref()
    }

    pub fn reset(&self) -> Option<&Tensor<'_>> {
        self.reset.as_ref()
    }

    pub fn all_tensors(&self) -> Vec<&Tensor<'_>> {
        let mut tensors = Vec::new();
        tensors.extend(self.constant_defns.iter());
        tensors.extend(self.input_dep_defns.iter());
        tensors.extend(self.time_dep_defns.iter());
        tensors.extend(self.state_dep_defns.iter());
        tensors.extend(self.state_dep_post_f_defns.iter());
        tensors.extend(self.dstate_dep_defns.iter());
        tensors.push(&self.state);
        if let Some(sd) = &self.state_dot {
            tensors.push(sd);
        }
        if let Some(inp) = &self.input {
            tensors.push(inp);
        }
        if let Some(lhs) = &self.lhs {
            tensors.push(lhs);
        }
        tensors.push(&self.rhs);
        if let Some(out) = &self.out {
            tensors.push(out);
        }
        if let Some(reset) = &self.reset {
            tensors.push(reset);
        }
        if let Some(stop) = &self.stop {
            tensors.push(stop);
        }
        tensors
    }

    pub fn take_state0_input_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.state0_input_deps)
    }

    pub fn take_dstate0_input_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.dstate0_input_deps)
    }

    pub fn take_rhs_state_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.rhs_state_deps)
    }

    pub fn take_rhs_input_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.rhs_input_deps)
    }

    pub fn take_out_input_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.out_input_deps)
    }

    pub fn take_out_state_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.out_state_deps)
    }

    pub fn take_mass_state_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.mass_state_deps)
    }

    pub fn take_mass_input_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.mass_input_deps)
    }

    pub fn take_reset_state_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.reset_state_deps)
    }

    pub fn take_reset_input_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.reset_input_deps)
    }

    pub fn take_stop_state_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.stop_state_deps)
    }

    pub fn take_stop_input_deps(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.stop_input_deps)
    }
}

/// Operations per element of `expr`. A function call counts as [CALL_OPS]: `sin` takes about as
/// long as 10 multiplies.
fn expr_ops(expr: &Ast) -> usize {
    const CALL_OPS: usize = 10;
    match &expr.kind {
        AstKind::Binop(b) => 1 + expr_ops(&b.left) + expr_ops(&b.right),
        AstKind::Monop(m) => 1 + expr_ops(&m.child),
        AstKind::Call(c) => CALL_OPS + c.args.iter().map(|a| expr_ops(a)).sum::<usize>(),
        AstKind::CallArg(a) => expr_ops(&a.expression),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        continuous::ModelInfo,
        discretise::DiscreteModel,
        execution::{DataLayout, Translation},
        parser::{parse_ds_string, parse_ms_string},
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn rhs_work_counts_contractions_and_calls() {
        let work = |text: &str| {
            let model = parse_ds_string(text).unwrap();
            DiscreteModel::build("work", &model).unwrap().rhs_work()
        };
        // a copy is one operation per element
        assert_eq!(work("u_i { x = 1, y = 2 } F_i { u_i }"), 2);
        // 3x3 contraction: 9 elements of a multiply
        assert_eq!(
            work("A_ij { (0:3,0:3): 1 } u_i { (0:3): 1 } F_i { A_ij * u_j }"),
            9
        );
        // multiply, sin, subtract
        assert_eq!(
            work("A_ij { (0:3,0:3): 1 } u_i { (0:3): 1 } F_i { A_ij * sin(u_j) - u_i }"),
            9 * 12
        );
    }

    fn write_temp_tns(name: &str, contents: &str) -> String {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("diffsl_{name}_{unique}.tns"));
        std::fs::write(&path, contents).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn test_circuit_model() {
        let text = "
        model resistor( i(t), v(t), r -> NonNegative) {
            v = i * r
        }
        model circuit(i(t)) {
            let inputVoltage = sin(t) 
            use resistor(v = inputVoltage)
            let doubleI = 2 * i
        }
        ";
        let models = parse_ms_string(text).unwrap();
        let model_info = ModelInfo::build("circuit", &models).unwrap();
        assert_eq!(model_info.errors.len(), 0);
        let discrete = DiscreteModel::from(&model_info);
        assert_eq!(discrete.input_dep_defns().len(), 0);
        assert_eq!(discrete.constant_defns().len(), 0);
        assert_eq!(discrete.time_dep_defns.len(), 1);
        assert_eq!(discrete.time_dep_defns[0].name(), "inputVoltage");
        assert_eq!(discrete.state_dep_defns.len(), 1);
        assert_eq!(discrete.state_dep_defns[0].name(), "doubleI");
        assert_eq!(discrete.lhs().unwrap().name(), "M");
        assert_eq!(discrete.rhs.name(), "F");
        assert_eq!(discrete.state.shape()[0], 1);
        assert_eq!(discrete.state.elmts().len(), 1);
        assert_eq!(discrete.out().unwrap().elmts().len(), 3);
        println!("{discrete}");
    }
    #[test]
    fn rate_equation() {
        let text = "
        model logistic_growth(r -> NonNegative, k -> NonNegative, y(t), t, z(t) ) { 
            dot(y) = r * y * (1 - y / k)
            y(0) = 1.0
            z = 2 * y
        }
        ";
        let models = parse_ms_string(text).unwrap();
        let model_info = ModelInfo::build("logistic_growth", &models).unwrap();
        assert_eq!(model_info.errors.len(), 0);
        let discrete = DiscreteModel::from(&model_info);
        assert_eq!(discrete.out().unwrap().elmts()[0].expr().to_string(), "y");
        assert_eq!(discrete.out().unwrap().elmts()[1].expr().to_string(), "t");
        assert_eq!(discrete.out().unwrap().elmts()[2].expr().to_string(), "z");
        println!("{discrete}");
    }

    #[test]
    fn tensor_classification() {
        let text = "
            in_i { r = 1, k = 1 }
            z { 2 * r }
            g { 2 * t }
            u_i {
                y = 1,
                z = 0,
            }
            u2_i {
                2 * y,
                2 * z,
            }
            dudt_i {
                dydt = 0,
                dzdt = 0,
            }
            dudt2_i {
                2 * dydt,
                0,
            }
            M_i {
                dydt,
                0,
            }
            F_i {
                (r * y) * (1 - (y / k)),
                (2 * y) - z,
            }
            out_i {
                y,
                t,
                z,
            }
        ";
        let model = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model).unwrap();
        assert_eq!(
            model
                .constant_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            Vec::<&str>::new()
        );
        assert_eq!(
            model
                .input_dep_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["z"]
        );
        assert_eq!(
            model
                .time_dep_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["g"]
        );
        assert_eq!(
            model
                .state_dep_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["u2"]
        );
        assert_eq!(
            model
                .dstate_dep_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["dudt2"]
        );
    }

    #[test]
    fn state_dep_post_f_defns() {
        let text = "
            u_i {
                y = 1,
            }
            pre_i {
                2 * y,
            }
            F_i {
                y,
            }
            post_i {
                3 * y,
            }
        ";
        let model = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model).unwrap();
        assert_eq!(
            model
                .state_dep_post_f_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["post"]
        );
        assert_eq!(
            model
                .state_dep_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["pre"]
        );
    }

    macro_rules! count {
        () => (0usize);
        ( $x:tt $($xs:tt)* ) => (1usize + count!($($xs)*));
    }

    macro_rules! full_model_tests {
        ($($name:ident: $text:literal [$($error:literal,)*],)*) => {
        $(
            #[test]
            fn $name() {
                let model_text = $text;
                let model = parse_ds_string(model_text).unwrap();
                match DiscreteModel::build("$name", &model) {
                    Ok(model) => {
                        if (count!($($error)*) != 0) {
                            panic!("Should have failed: {}", model)
                        }
                    }
                    Err(e) => {
                        if (count!($($error)*) == 0) {
                            panic!("Should have succeeded: {}", e.as_error_message(model_text))
                        } else {
                            $(
                                if !e.has_error_contains($error) {
                                    panic!("Expected error '{}' not found in '{}'", $error, e.as_error_message(model_text));
                                }
                            )*
                        }
                    }
                };
            }
        )*
        }
    }

    full_model_tests! (
        logistic: "
            in_i { r  = 1, k = 1, }
            u_i {
                y = 1,
                z = 0,
            }
            dudt_i {
                dydt = 0,
                dzdt = 0,
            }
            M_i {
                dydt,
                0,
            }
            F_i {
                (r * y) * (1 - (y / k)),
                (2 * y) - z,
            }
            out_i {
                y,
                t,
                z,
            }
        " [],
        logistic_single_state: "
            in { r  = 1, }
            u {
                y = 1,
            }
            dudt {
                dydt = 0,
            }
            M {
                dydt,
            }
            F {
                (r * y) * (1 - y),
            }
            out {
                y,
            }
        " [],
        logistic_no_m: "
            in { r  = 1, }
            u {
                y = 1,
            }
            F {
                (r * y) * (1 - y),
            }
            out {
                y,
            }
        " [],
        logistic_no_m2: "
            in { r  = 1, }
            u_i {
                x = 1,
                y = 1,
            }
            F_i {
                (r * x) * (1 - x),
                (r * y) * (1 - y),
            }
            out {
                y,
            }
        " [],
        scalar_state_as_vector: "
            in { r  = 1, }
            u_i {
                y = 1,
            }
            dudt_i {
                dydt = 0,
            }
            M_i {
                dydt,
            }
            F_i {
                (r * y) * (1 - y),
            }
            out {
                y,
            }
        " [],
        logistic_matrix: "
            in_i { r  = 1, k = 1, }
            sm_ij {
                (0..2, 0..2): 1,
            }
            I_ij {
                (0:2, 0:2): sm_ij,
                (2, 2): 1,
                (3, 3): 1,
            }
            u_i {
                (0:2): y = 1,
                (2:4): z = 0,
            }
            dudt_i {
                (0:2): dydt = 0,
                (2:4): dzdt = 0,
            }
            rhs_i {
                (r * y_i) * (1 - (y_i / k)),
                (2 * y_i) - z_i,
            }
            M_i {
                dydt_i,
                0,
                0,
            }
            F_i {
                I_ij * rhs_i,
            }
            out_i {
                y_i,
                t,
                z_i,
            }
        " [],
        error_missing_specials: "" ["missing 'u' array", "missing 'F' array",],
        error_state_lhs_rhs_same: "
            u_i {
                y = 1,
            }
            F_i {
                y,
                1,
            }
        " ["F and u must have the same shape",],
        error_dep_on_dudt: "
            u_i {
                y = 1,
            }
            dudt_i {
                dydt = 0,
            }
            F_i {
                dydt,
            }
            stop_i {
                dydt,
            }
            out_i {
                dydt,
            }
        " ["F must not be dependent on dudt", "stop must not be dependent on dudt", "out must not be dependent on dudt",],
        error_m_dep_on_u: "
            u_i {
                y = 1,
            }
            y2_i {
                2 * y,
            }
            dudt_i {
                dydt = 0,
            }
            M_i {
                y2_i,
            }
            F_i {
                y,
            }
            out_i {
                y,
            }
        " ["M must not be dependent on u",],
        error_use_in_list: "
            in = [ a ]
            a { 1 }
            u { y = 1 }
            F { y }
        " ["input list is no longer supported",],
    );

    macro_rules! tensor_fail_tests {
        ($($name:ident: $text:literal errors [$($error:literal,)*],)*) => {
        $(
            #[test]
            fn $name() {
                let tensor_text = $text;
                let model_text = format!("
                    {}
                    u_i {{
                        y = 1,
                    }}
                    F_i {{
                        y,
                    }}
                    out_i {{
                        y,
                    }}
                ", tensor_text);
                let model = parse_ds_string(model_text.as_str()).unwrap();
                match DiscreteModel::build("$name", &model) {
                    Ok(model) => {
                        if (count!($($error)*) != 0) {
                            panic!("Should have failed: {}", model)
                        }
                    }
                    Err(e) => {
                        if (count!($($error)*) == 0) {
                            panic!("Should have succeeded: {}", e.as_error_message(model_text.as_str()))
                        } else {
                            $(
                                if !e.has_error_contains($error) {
                                    panic!("Expected error '{}' not found in '{}'", $error, e.as_error_message(model_text.as_str()));
                                }
                            )*
                        }
                    }
                };
            }
        )*
        }
    }

    macro_rules! tensor_tests {
        ($($name:ident: $text:literal expect $tensor_name:literal = $tensor_string:literal,)*) => {
        $(
            #[test]
            fn $name() {
                let tensor_text = $text;
                let model_text = format!("
                    {}
                    u_i {{
                        y = 1,
                    }}
                    F_i {{
                        y,
                    }}
                    out_i {{
                        y,
                    }}
                ", tensor_text);
                let model = parse_ds_string(model_text.as_str()).unwrap();
                match DiscreteModel::build("$name", &model) {
                    Ok(model) => {
                        let tensor = model.constant_defns().iter().chain(model.input_dep_defns().iter()).chain(model.time_dep_defns().iter()).find(|t| t.name() == $tensor_name).unwrap();
                        let tensor_string = format!("{}", tensor).chars().filter(|c| !c.is_whitespace()).collect::<String>();
                        let tensor_check_string = $tensor_string.chars().filter(|c| !c.is_whitespace()).collect::<String>();
                        assert_eq!(tensor_string, tensor_check_string);
                    }
                    Err(e) => {
                        panic!("Should have succeeded: {}", e.as_error_message(model_text.as_str()))
                    }
                };
            }
        )*
        }
    }

    tensor_fail_tests!(
        error_scalar: "r {1, 2}" errors ["cannot have more than one element in a scalar",],
        error_reserved_name_n: "N { 1 }" errors ["N is a reserved name",],
        error_reserved_name_indices: "indices_i { 1, 2 }" errors ["indices is a reserved name",],
        error_reserved_name_block: "r_i { indices = 1, 2 }" errors ["indices is a reserved name",],
        error_cannot_find: "r { k }" errors ["cannot find variable k",],
        error_different_shape: "a_i { 1, 2 } b_i { 1, 2, 3 } c_i { a_i + b_i }" errors ["cannot broadcast shapes: [2], [3]",],
        too_many_indices: "A_i { 1, 2 } B_i { (0:2): A_ij }" errors ["too many permutation indices",],
        bcast_expr_to_elmt: "A_i { 1, 2 } B_i { (0:2): A_i, (2:3): A_i }" errors ["cannot broadcast expression shape [2] to tensor element shape [1]",],
        error_index1: "A_ij { (0:3, 0:3): 1.0 } B_i { A_ij[1:3] }" errors ["can only index dense 1D variables",],
        error_index2: "A_i { (2): 1.0 } B_i { A_i[1:3] }" errors ["can only index dense 1D variables",],
        error_index3: "A_i { 0.0, 1.0, 2.0 } B_i { (0:1): A_i[1:3] }" errors ["cannot broadcast expression shape [2] to tensor element shape [1]",],
        error_index4: "A { 1.0 } B { A[0] }" errors ["can only index dense 1D variables",],
        error_broadcast_vect_matrix: "A_ij { (0:3, 0:2): 1.0 } b_i { (0:2): 1.0 } c_ij { A_ij + b_i }" errors ["cannot broadcast shapes: [3, 2], [2]",],
        error_divide_by_zero: "a_i { (0): 1, (2): 2 } b_i { (2): 1 } c_i { a_i / b_i }" errors ["divide-by-zero",],
        error_divide_by_zero2: "a_i { (0:3): 1 } b_i { (2): 1 } c_i { a_i / b_i }" errors ["divide-by-zero",],
        slice_sparse_vec: "A_i { (0): 1, (2): 3 } B_i { A_i[0:1] }" errors ["can only index dense 1D variables",],
        piecewise_even_args: "r { piecewise(0.0, 1.0) }" errors ["requires an odd number of arguments >= 3",],
        piecewise_one_arg: "r { piecewise(0.0) }" errors ["requires an odd number of arguments >= 3",],
    );

    tensor_tests!(
        sparse_dense_concat: "a_i { (0): 1, (2): 3 } b_i { 4, 5 } r_i { a_i, b_i }" expect "r" = "r_i (5s) { (0)(3s): a_i (3s) , (3)(2): b_i (2) }",
        exp_sparse_vec: "a_i { (0): 1, (2): 3 } r_i { exp(a_i) }" expect "r" = "r_i (3) { (0)(3): exp(a_i) (3)}",
        max_sparse_scalar: "a_i { (0): 1, (2): 3 } r_i { max(a_i, 2) }" expect "r" = "r_i (3) { (0)(3): max(a_i, 2) (3) }",
        sparse_mat_vec_mul: "A_ij { (1, 1): 2 } b_j { (1): 3 } r_i { A_ij * b_j }" expect "r" = "r_i (2s) { (0)(2s): A_ij * b_j (2s,2s) }",
        sparse_broadcast_to_sparse: "A_i { (1): 2 } B_ij { (0:2, 0:2): A_i }" expect "B" = "B_ij (2s,2) { (0,0)(2s,2): A_i (2s) }",
        sparse_contract_to_sparse: "A_ij { (1, 1): 2 } B_i { A_ij }" expect "B" = "B_i (2s) { (0)(2s): A_ij (2s,2s) }",
        diag_sparse_add: "a_ij { (0..2, 0..2): 2 } b_ij { (1, 1): 3 } c_ij { a_ij + b_ij }" expect "c" = "c_ij (2i,2i) { (0,0)(2i,2i): a_ij + b_ij (2i,2i) }",
        diag_dense_mul: "a_ij { (0..2, 0..2): 2 } b_ij { (0:2, 0:2): 3 } c_ij { a_ij * b_ij }" expect "c" = "c_ij (2i,2i) { (0,0)(2i,2i): a_ij * b_ij (2i,2i) }",
        diag_dense_add: "a_ij { (0..2, 0..2): 2 } b_ij { (0:2, 0:2): 3 } c_ij { a_ij + b_ij }" expect "c" = "c_ij (2,2) { (0,0)(2,2): a_ij + b_ij (2,2) }",
        sparse_dense_mat_add: "a_ij { (2, 2): 2 } b_ij { (0:3, 0:3): 3 } c_ij { a_ij + b_ij }" expect "c" = "c_ij (3,3) { (0,0)(3,3): a_ij + b_ij (3,3) }",
        sparse_dense_mat_mul: "a_ij { (2, 2): 2 } b_ij { (0:3, 0:3): 3 } c_ij { a_ij * b_ij }" expect "c" = "c_ij (3s,3s) { (0,0)(3s,3s): a_ij * b_ij (3s,3s) }",
        sparse_dense_mat_mul2: "a_ij { (0, 0): 2, (1, 1): 1 } b_ij { (0:2, 0:2): 3 } c_ij { a_ij * b_ij }" expect "c" = "c_ij (2i,2i) { (0,0)(2i,2i): a_ij * b_ij (2i,2i) }",
        sparse_dense_vec_add: "a_i { (2): 2 } b_i { (0:3): 3 } c_i { a_i + b_i }" expect "c" = "c_i (3) { (0)(3): a_i + b_i (3) }",
        sparse_dense_vec_add2: "a_i { (2): 2 } b_i { (0:3): 3 } c_i { b_i + a_i }" expect "c" = "c_i (3) { (0)(3): b_i + a_i (3) }",
        sparse_sparse_vec_add:  "a_i { (2): 2 } b_i { (0): 3, (2): 4 } c_i { a_i + b_i }" expect "c" = "c_i (3s) { (0)(3s): a_i + b_i (3s) }",
        sparse_sparse_vec_add2:  "a_i { (2): 2 } b_i { (0): 3, (2): 4 } c_i { b_i + a_i }" expect "c" = "c_i (3s) { (0)(3s): b_i + a_i (3s) }",
        sparse_sparse_vec_add3: "a_i { (1): 1, (2): 2 } b_i { (0): 3, (2): 4 } c_i { a_i + b_i }" expect "c" = "c_i (3) { (0)(3): a_i + b_i (3) }",
        sparse_dense_vec_mul: "a_i { (2): 2 } b_i { (0:3): 3 } c_i { a_i * b_i }" expect "c" = "c_i (3s) { (0)(3s): a_i * b_i (3s) }",
        sparse_dense_vec_mul2: "a_i { (2): 2 } b_i { (0:3): 3 } c_i { b_i * a_i }" expect "c" = "c_i (3s) { (0)(3s): b_i * a_i (3s) }",
        two_dim_sparse_add: "A_ij { (0, 0): 1, (1, 0): 1, (1, 1): 1 } B_ij { (1, 1): 1 } C_ij { A_ij + B_ij }" expect "C" = "C_ij (2s,2s) { (0, 0)(2s,2s): A_ij + B_ij (2s,2s) }",
        mat_mul_sparse_vec: "A_ij { (0, 0): 1, (1, 0): 2, (1, 1): 3 } x_i { (1): 1 } b_i { A_ij * x_j }" expect "b" = "b_i (2s) { (0)(2s): A_ij * x_j (2s, 2s) }",
        add_sparse_vecs: "a_i { (2): 3 } b_i { (1): 2, (2): 4 } c_i { a_i + b_i }" expect "c" = "c_i (3s) { (0)(3s): a_i + b_i (3s) }",
        add_sparse_vecs_to_dense: "a_i { (0): 1, (2): 3 } b_i { (1): 2, (2): 4 } c_i { a_i + b_i }" expect "c" = "c_i (3) { (0)(3): a_i + b_i (3) }",
        row_vec: "a_ij { (0, 0): 1, (0, 1): 2 } b_i { (0:3): 1 } c_i { a_ij * b_j[0:2] }" expect "c" = "c_i (1) { (0)(1): a_ij * b_j[0:2] (1, 2) }",
        col_vec: "a_ij { (0, 0): 1, (1, 0): 2 } b_i { (0:2): a_ij }" expect "b" = "b_i (2) { (0)(2): a_ij (2, 1) }",
        broadcast_vect_matrix: "A_ij { (0:3, 0:2): 1.0 } b_i { (0:2): 1.0 } c_ij { A_ij + b_j }" expect "c" = "c_ij (3,2) { (0,0)(3,2): A_ij + b_j (3,2) }",
        contract_2d_to_1d: "A_ij { (0:3, 0:3): 1.0 } B_i { A_ij }" expect "B" = "B_i (3) { (0)(3): A_ij (3, 3) }",
        index: "A_i { 0.0, 1.0, 2.0 } B { A_i[1] }" expect "B" = "B { (): A_i[1] }",
        index2: "A_i { 0.0, 1.0, 2.0 } B_i { A_i[1:3] }" expect "B" = "B_i(2) { (0)(2):A_i[1:3](2) }",
        index3: "A_ij { (0:2, 0:2): 1 } g_i { 0, 1, 2 } b_i { A_ij * g_j[0:2] }" expect "b" = "b_i (2) { (0)(2): A_ij * g_j[0:2] (2, 2) }",
        index_n_scalar: "A_i { 0.0, 1.0, 2.0 } B { A_i[N % 2] }" expect "B" = "B { (): A_i[N % 2] }",
        index_n_range: "A_i { 0.0, 1.0, 2.0, 3.0 } B_i { A_i[N:N+2] }" expect "B" = "B_i(2) { (0)(2):A_i[N:N + 2](2) }",
        index_n_range_contraction: "A_ij { (0:2, 0:2): 1 } g_i { 0, 1, 2 } b_i { A_ij * g_j[N:N+2] }" expect "b" = "b_i (2) { (0)(2): A_ij * g_j[N:N + 2] (2, 2) }",
        prefix_minus: "A { 1.0 / -2.0 }" expect "A" = "A { (): 1 / (-2) }",
        time: "A_i { t }" expect "A" = "A_i (1) { (0)(1):  t }",
        named_blk: "A_i { (0:3): y = 1, 2 }" expect "A" = "A_i (4) { (0)(3): y = 1, (3)(1): 2 }",
        dense_vect_implicit: "A_i { 1, 2, 3 }" expect "A" = "A_i (3) { (0)(1): 1, (1)(1): 2, (2)(1): 3 }",
        dense_vect_explicit: "A_i { (0:3): 1, (3:4): 2 }" expect "A" = "A_i (4) { (0)(3): 1, (3)(1): 2 }",
        dense_vect_mix: "A_i { (0:3): 1, 2 }" expect "A" = "A_i (4) { (0)(3): 1, (3)(1): 2 }",
        diag_matrix: "A_ij { (0, 0): 1, (1, 1): 4 }" expect "A" = "A_ij (2i,2i) { (0, 0)(1, 1): 1, (1, 1)(1, 1): 4 }",
        sparse_matrix: "A_ij { (0, 0): 1, (0, 1): 2, (1, 1): 4 }" expect "A" = "A_ij (2s,2s) { (0, 0)(1, 1): 1, (0, 1)(1, 1): 2, (1, 1)(1, 1): 4 }",
        sparse_row_matrix: "A_ij { (0, 1): 2, (0, 2): 4 }" expect "A" = "A_ij (1s,3s) { (0, 1)(1, 1): 2, (0, 2)(1, 1): 4 }",
        same_sparsity: "A_i { (0): 1, (1): 1, (3): 1 } B_i { (0): 2, (1): 3, (3): 4 } C_i { A_i + B_i, }" expect "C" = "C_i (4s) { (0)(4s): A_i + B_i (4s) }",
        diagonal: "A_ij { (0..2, 0..2): 1 } " expect "A" = "A_ij (2i,2i) { (0, 0)(2i, 2i): 1 }",
        concat_diags: "A_ij { (0..2, 0..2): 1 } B_ij { (0:2, 0:2): A_ij, (2, 2): 1 }" expect "B" = "B_ij (3i,3i) { (0, 0)(2i,2i): A_ij (2i, 2i), (2, 2)(1, 1): 1 }",
        sparse_matrix_vect_multiply: "A_ij { (0, 0): 1, (1, 0): 2, (1, 1): 3 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" = "b_i (2) { (0)(2): A_ij * x_j (2s, 2s) }",
        diag_matrix_vect_multiply: "A_ij { (0, 0): 1, (1, 1): 3 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" = "b_i (2) { (0)(2): A_ij * x_j (2i, 2i) }",
        dense_matrix_vect_multiply: "A_ij {  (0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" = "b_i (2) { (0)(2): A_ij * x_j (2, 2) }",
        sparse_matrix_vect_multiply_zero_row: "A_ij { (0, 0): 1, (0, 1): 2 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" = "b_i (1) { (0)(1): A_ij * x_j (1, 2) }",
        mat_mul_sparse_vec_out: "A_ij { (1, 0): 2, (1, 1): 3 } x_i { (0:2): 1 } b_i { A_ij * x_j }" expect "b" = "b_i (2s) { (0)(2s): A_ij * x_j (2s, 2s) }",
    );

    #[test]
    fn multi_block_state0_input_deps_test() {
        // each case is (u_i definition, expected state0_input_deps), see issue #147
        let cases: Vec<(&str, &str, Vec<(usize, usize)>)> = vec![
            ("y0 = 1.0", "x = 1.0, y = y0", vec![(1, 0)]),
            ("y0 = 1.0", "x = y0, y = y0", vec![(0, 0), (1, 0)]),
            ("k = 0.1, y0 = 1.0", "x = k, y = y0", vec![(0, 0), (1, 1)]),
            (
                "k = 0.1, y0 = 1.0",
                "x = k, y = 1.0, z = y0",
                vec![(0, 0), (2, 1)],
            ),
            (
                "k = 0.1, y0 = 1.0",
                "x = y0, y = 1.0, z = k",
                vec![(0, 1), (2, 0)],
            ),
        ];
        for (inputs, states, expected) in cases {
            let full_text = format!(
                "
                in_i {{ {inputs} }}
                u_i {{ {states} }}
                F_i {{ -u_i }}
                out_i {{ u_i }}
            "
            );
            let model = parse_ds_string(full_text.as_str()).unwrap();
            let mut discrete_model =
                match DiscreteModel::build("multi_block_state0_input_deps_test", &model) {
                    Ok(model) => model,
                    Err(e) => panic!("{}", e.as_error_message(full_text.as_str())),
                };
            assert_eq!(
                discrete_model.take_state0_input_deps(),
                expected,
                "failed state0_input_deps for u_i {{ {states} }}"
            );
        }
    }

    #[test]
    fn multi_block_dstate0_input_deps_test() {
        let full_text = "
            in_i { k = 0.1, y0 = 1.0 }
            u_i { x = 1.0, y = 1.0 }
            dudt_i { dxdt = 0.0, dydt = y0 }
            M_i { dxdt, dydt }
            F_i { -u_i }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let mut discrete_model =
            DiscreteModel::build("multi_block_dstate0_input_deps_test", &model).unwrap();
        assert_eq!(discrete_model.take_dstate0_input_deps(), vec![(1, 1)]);
        assert_eq!(discrete_model.take_state0_input_deps(), vec![]);
    }

    #[test]
    fn named_state_block_does_not_leak_input_deps_test() {
        let full_text = "
            in_i { y0 = 1.0 }
            u_i { x = 1.0, y = y0 }
            F_i { -y, -x }
            out_i { u_i }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let mut discrete_model =
            DiscreteModel::build("named_state_block_does_not_leak_input_deps_test", &model)
                .unwrap();
        assert_eq!(discrete_model.take_state0_input_deps(), vec![(1, 0)]);
        assert_eq!(discrete_model.take_rhs_input_deps(), vec![]);
        assert_eq!(discrete_model.take_rhs_state_deps(), vec![(0, 1), (1, 0)]);
    }

    #[test]
    fn tensor_state_input_dep_mass_test() {
        let full_text = "
            in_i { (0:2): p = 1 }
            u_i { p_i }
            dudt_i { p_i }
            M_i { dudt_i[1] + p_i[0], dudt_i[0] + p_i[1] }
            F_i { u_i }
        ";

        let model = parse_ds_string(full_text).unwrap();
        let mut discrete_model =
            DiscreteModel::build("tensor_state_input_dep_mass_test", &model).unwrap();
        assert_eq!(
            discrete_model.take_state0_input_deps(),
            vec![(0, 0), (1, 1)]
        );
        assert_eq!(
            discrete_model.take_dstate0_input_deps(),
            vec![(0, 0), (1, 1)]
        );
        assert_eq!(
            discrete_model.take_rhs_state_deps(),
            vec![(0, 0), (1, 1)],
            "failed rhs_state_deps"
        );
        assert_eq!(
            discrete_model.take_rhs_input_deps(),
            vec![],
            "failed rhs_input_deps"
        );
        assert_eq!(discrete_model.take_out_state_deps(), vec![]);
        assert_eq!(discrete_model.take_out_input_deps(), vec![]);
        assert_eq!(discrete_model.take_mass_state_deps(), vec![(0, 1), (1, 0)]);
        assert_eq!(discrete_model.take_mass_input_deps(), vec![(0, 0), (1, 1)]);
        assert_eq!(discrete_model.take_reset_state_deps(), vec![]);
        assert_eq!(discrete_model.take_reset_input_deps(), vec![]);
        assert_eq!(discrete_model.take_stop_state_deps(), vec![]);
        assert_eq!(discrete_model.take_stop_input_deps(), vec![]);
    }

    #[test]
    fn tensor_reset_stop_deps_test() {
        let full_text = "
            in_i { k = 0.1, y0 = 1.0 }
            u_i { x = y0, y = y0 }
            F_i { -k * u_i }
            stop_i { x - k }
            reset_i { 2.0 * x, k * y }
            out_i { u_i }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let mut discrete_model =
            DiscreteModel::build("tensor_reset_stop_deps_test", &model).unwrap();
        assert_eq!(discrete_model.take_stop_state_deps(), vec![(0, 0)]);
        assert_eq!(discrete_model.take_stop_input_deps(), vec![(0, 0)]);
        assert_eq!(discrete_model.take_reset_state_deps(), vec![(0, 0), (1, 1)]);
        assert_eq!(discrete_model.take_reset_input_deps(), vec![(1, 0)]);
    }

    #[test]
    fn tensor_state_input_dep_logistic_test() {
        let full_text = "
            in_i { r = 1, k = 1 }
            u_i {
                y = 0.1,
                z = 0,
            }
            dudt_i {
                dydt = 0,
                dzdt = 0,
            }
            M_i {
                dydt,
                0,
            }
            F_i {
                (r * y) * (1 - (y / k)),
                (2 * y) - z,
            }
            out_i {
                3 * y,
                4 * z,
            }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let mut discrete_model =
            DiscreteModel::build("tensor_state_input_dep_logistic_test", &model).unwrap();
        assert_eq!(discrete_model.take_state0_input_deps(), vec![]);
        assert_eq!(discrete_model.take_dstate0_input_deps(), vec![]);
        assert_eq!(
            discrete_model.take_rhs_state_deps(),
            vec![(0, 0), (1, 0), (1, 1)]
        );
        assert_eq!(discrete_model.take_rhs_input_deps(), vec![(0, 0), (0, 1)]);
        assert_eq!(discrete_model.take_out_state_deps(), vec![(0, 0), (1, 1)]);
        assert_eq!(discrete_model.take_out_input_deps(), vec![]);
        assert_eq!(discrete_model.take_mass_state_deps(), vec![(0, 0)]);
        assert_eq!(discrete_model.take_mass_input_deps(), vec![]);
    }

    macro_rules! tensor_state_input_dep_test {
        ($($name:ident: $text:literal expect $expected_state_state_deps:expr ; $expected_state_inputs_deps:expr,)*) => {
        $(
            #[test]
            fn $name() {
                let full_text = format!("
                    in_i {{ (0:2): p = 1 }}
                    u_i {{ p_i }}
                    {}
                    out_i {{ u_i, }}
                ", $text);

                let model = parse_ds_string(full_text.as_str()).unwrap();
                #[allow(unused_variables)]
                let mut discrete_model = match DiscreteModel::build("$name", &model) {
                    Ok(model) => model,
                    Err(e) => {
                        panic!("{}", e.as_error_message(full_text.as_str()));
                    }
                };
                assert_eq!(discrete_model.take_state0_input_deps(), vec![(0,0), (1,1)]);
                assert_eq!(discrete_model.take_rhs_state_deps(), $expected_state_state_deps, "failed rhs_state_deps");
                assert_eq!(discrete_model.take_rhs_input_deps(), $expected_state_inputs_deps, "failed rhs_input_deps");
                assert_eq!(discrete_model.take_out_state_deps(), vec![(0,0), (1,1)]);
                assert_eq!(discrete_model.take_out_input_deps(), vec![]);
            }
        )*
        }
    }

    tensor_state_input_dep_test! {
        tsi_just_u: "F_i { u_i }" expect vec![(0, 0), (1, 1)] ; vec![],
        tsi_just_p: "F_i { p_i }" expect vec![] ; vec![(0, 0), (1, 1)],
        tsi_index: "F_i { u_i[1], p_i[0] }" expect vec![(0, 1)] ; vec![(1, 0)],
        tsi_index2: "F_i { u_i[1:2], p_i[0:1] }" expect vec![(0, 1)] ; vec![(1, 0)],
        tsi_sparse_mat_mul: "A_ij { (1, 1): 1 } zeros_i { (0:2): 0, } F_i { A_ij * u_j + zeros_i }" expect vec![(1, 1)] ; vec![],
        tsi_sparse_mat_mul2: "A_ij { (0, 0): 1, (0, 1): 1, (1, 1): 1 } F_i { A_ij * u_j }" expect vec![(0, 0), (0, 1), (1, 1)] ; vec![],
        tsi_diag_mat_mul: "A_ij { (0..2, 0..2): 1 } F_i { A_ij * u_j }" expect vec![(0,0), (1,1)] ; vec![],
        tsi_sparse_vec_add: "a_i { (1): u_i[0] }  F_i { a_i + u_i }" expect vec![(0, 0), (1, 0), (1, 1)] ; vec![],
        tsi_dense_vec_add: "a_i { u_i[1], u_i[0] }  F_i { a_i + u_i }" expect vec![(0, 0), (0, 1), (1, 0), (1, 1)] ; vec![],
        tsi_dense_vec_mul: "a_i { u_i[1], u_i[0] }  F_i { a_i * u_i }" expect vec![(0, 0), (0, 1), (1, 0), (1, 1)] ; vec![],
        tsi_dense_mat_mul: "A_ij { (0:2,0:2): 1 } F_i { A_ij * u_j }" expect vec![(0,0), (0,1), (1,0), (1,1)] ; vec![],
        tsi_dense_mat_mul2: "A_ij { (0:2,0:2): 1 } a_i { u_i[0], p_i[0] } b_i { A_ij * a_j } c_i { A_ij * b_j} F_i { A_ij * c_j }" expect vec![(0,0), (1,0)] ; vec![(0, 0), (1, 0)],
        tsi_vec: "a_i { p_i } F_i { 2 * (a_i + u_i) }" expect vec![(0,0), (1,1)] ; vec![(0,0), (1,1)],
        tsi_dense_mat_mul3: "A_ij { (0,0): 1, (0, 1): 1, (1, 1): 1, (2, 2): 1, (3, 3): 1 } a_i { u_i, u_i }  b_i { A_ij * a_j } c_i { A_ij * b_j} F_i { c_i[0:2] }" expect vec![(0,0), (0,1), (1,1)] ; vec![],
        tsi_broadcast: "a_ij { (0:2,0:2): p_j } F_i { a_ij }" expect vec![] ; vec![(0,0), (0,1), (1,0), (1,1)],
        tsi_broadcast2: "a_ij { (0:2,0:2): u_j } F_i { a_ij }" expect vec![(0,0), (0,1), (1,0), (1,1)] ; vec![],
        tsi_contract: "a_ij { (0,0): u_i[0], (0, 1): u_i[1], (1, 0): p_i[0], (1, 1): p_i[1] } F_i { a_ij }" expect vec![(0,0), (0,1)] ; vec![(1,0), (1,1)],
        tsi_broadcast3: "F_i { (0:2): u_i[0] }" expect vec![(0,0), (1,0)] ; vec![],
        tsi_diag_mat_mul2: "A_ij { (0..2, 0..2): p_i } F_i { A_ij * u_j }" expect vec![(0,0), (1,1)] ; vec![(0,0), (1,1)],
        tsi_concat: "F_i { (0): u_i[0], (1): p_i[0] }" expect vec![(0,0)] ; vec![(1,0)],
        tsi_concat2: "a_ij { (0,0): u_i[0], (1,1): p_i[0] } F_i { a_ij }" expect vec![(0,0)] ; vec![(1,0)],
        tsi_expr: "a_i { y = u_i[0], z = u_i[1] } b_i { r = p_i[0], k = p_i[1] } F_i { (r * y) * (1 - y / k), (2 * y) - z }" expect vec![(0,0), (1,0), (1,1)] ; vec![(0,0), (0,1)],
    }

    // a broadcast of a scalar to a matrix, `s` depends on state 0 and `q` on input 1. Each row of the
    // matrix with a nonzero depends on both
    tensor_state_input_dep_test! {
        tsi_scalar_mul_diag: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0..2, 0..2): 1 } B_ij { s * q * A_ij } F_i { B_ij * c_j }" expect vec![(0,0), (1,0)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_diag2: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0..2, 0..2): 1 } F_i { s * q * A_ij * c_j }" expect vec![(0,0), (1,0)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_diag3: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0..2, 0..2): 1 } F_i { (A_ij * s * q) * u_j }" expect vec![(0,0), (1,0), (1,1)] ; vec![(0,1), (1,1)],
        tsi_scalar_div_diag: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0..2, 0..2): 1 } F_i { A_ij / s / q * c_j }" expect vec![(0,0), (1,0)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_sparse: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0, 0): 1, (0, 1): 1, (1, 1): 1 } B_ij { s * q * A_ij } F_i { B_ij * c_j }" expect vec![(0,0), (1,0)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_sparse2: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0, 0): 1, (0, 1): 1, (1, 1): 1 } F_i { s * q * A_ij * u_j }" expect vec![(0,0), (0,1), (1,0), (1,1)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_sparse_zero_col: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0, 1): 1, (1, 1): 1 } F_i { s * q * A_ij * c_j }" expect vec![(0,0), (1,0)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_sparse_zero_col2: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0, 1): 1, (1, 1): 1 } F_i { s * q * A_ij * u_j }" expect vec![(0,0), (0,1), (1,0), (1,1)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_sparse_zero_row: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (1, 1): 1 } z_i { (0:2): 0 } F_i { s * q * A_ij * c_j + z_i }" expect vec![(1,0)] ; vec![(1,1)],
        tsi_scalar_add_dense_mul_diag: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } A_ij { (0..2, 0..2): 1 } D_ij { (0:2, 0:2): 1 } B_ij { s + q + D_ij } F_i { A_ij * B_ij * c_j }" expect vec![(0,0), (1,0)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_dense: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } D_ij { (0:2, 0:2): 1 } F_i { s * q * D_ij * c_j }" expect vec![(0,0), (1,0)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_dense2: "s { u_i[0] } q { p_i[1] } D_ij { (0:2, 0:2): 1 } F_i { s * q * D_ij * u_j }" expect vec![(0,0), (0,1), (1,0), (1,1)] ; vec![(0,1), (1,1)],
        tsi_scalar_mul_vec_to_scalar: "s { u_i[0] } q { p_i[1] } c_i { 1, 2 } r { s * q * c_i } F_i { r, 1 }" expect vec![(0,0)] ; vec![(0,1)],
        tsi_dense_mul_add_diag_mul: "s { u_i[0] } c_i { 1, 2 } A_ij { (0..2, 0..2): 1 } D_ij { (0:2, 0:2): 1 } F_i { s * D_ij * c_j + A_ij * u_j * p_j }" expect vec![(0,0), (1,0), (1,1)] ; vec![(0,0), (1,1)],
        tsi_dense_add_mul_diag: "s { u_i[0] } A_ij { (0..2, 0..2): 1 } D_ij { (0:2, 0:2): 1 } F_i { (s * D_ij + u_j + p_j) * A_ij }" expect vec![(0,0), (1,0), (1,1)] ; vec![(0,0), (1,1)],
        tsi_dense_mul_nested_diag: "q { p_i[1] } c_i { 1, 2 } A_ij { (0..2, 0..2): 1 } D_ij { (0:2, 0:2): 1 } F_i { c_j * (D_ij * u_j * (q + A_ij * p_j)) }" expect vec![(0,0), (0,1), (1,0), (1,1)] ; vec![(0,0), (0,1), (1,1)],
        tsi_row_vec_mul_sparse: "c_i { 1, 2 } A_ij { (0, 0): 1, (0, 1): 1, (1, 1): 1 } F_i { u_i * p_i * A_ij * c_j }" expect vec![(0,0), (1,1)] ; vec![(0,0), (1,1)],
        tsi_col_vec_mul_sparse: "c_i { 1, 2 } A_ij { (0, 0): 1, (0, 1): 1, (1, 1): 1 } F_i { u_j * p_j * A_ij * c_j }" expect vec![(0,0), (0,1), (1,1)] ; vec![(0,0), (0,1), (1,1)],
    }

    /// One dependency for each row and state, not for each element of `D_ij` and state.
    #[test]
    fn dense_contraction_merges_deps() {
        let n = 10;
        let all: Vec<_> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).collect();
        for expr in ["s * D_ij * u_j", "D_ij * interp1d(xs_k, ys_k, u_j)"] {
            let text = format!(
                "
                D_ij {{ (0:{n}, 0:{n}): 1 }}
                xs_i {{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }}
                u_i {{ (0:{n}): y = 1 }}
                s {{ u_i * u_i }}
                ys_i {{ 2 * u_i }}
                F_i {{ {expr} }}
            "
            );
            let model = parse_ds_string(&text).unwrap();
            let mut discrete_model = DiscreteModel::build("$name", &model).unwrap();
            let expr_layout = discrete_model.rhs().elmts()[0].expr_layout();
            assert_eq!(expr_layout.state_dependencies().len(), n * n, "{expr}");
            assert_eq!(discrete_model.take_rhs_state_deps(), all, "{expr}");
        }
    }

    #[test]
    fn test_stop() {
        let text_no_stop = "
        u_i {
            y = 1,
        }
        F_i {
            y * (1 - y),
        }
        out {
            y,
        }
        ";
        let text_stop = text_no_stop.to_owned() + "stop_i { y - 0.5 }";
        let model_ds_no_stop = parse_ds_string(text_no_stop).unwrap();
        let model_ds = parse_ds_string(text_stop.as_str()).unwrap();
        let model_no_stop = DiscreteModel::build("$name", &model_ds_no_stop).unwrap();
        let model = DiscreteModel::build("$name", &model_ds).unwrap();
        assert!(model_no_stop.stop().is_none());
        assert_eq!(
            model.stop().unwrap().elmts()[0].expr().to_string(),
            "y - 0.5"
        );
        assert_eq!(model.stop().unwrap().name(), "stop");
        assert_eq!(model.stop().unwrap().elmts().len(), 1);
    }

    #[test]
    fn test_reset_requires_same_shape_as_state() {
        let text = "
        u_i {
            y = 1,
            z = 2,
        }
        F_i {
            y,
            z,
        }
        reset_i {
            2 * y,
        }
        ";
        let model_ds = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model_ds);
        assert!(
            model.is_err(),
            "reset_i should be required to match the shape of u_i and F_i"
        );
    }

    #[test]
    fn test_reset_must_not_depend_on_dudt() {
        let text = "
        u_i {
            y = 1,
        }
        dudt_i {
            dydt = 0,
        }
        F_i {
            y,
        }
        reset_i {
            dydt,
        }
        ";
        let model_ds = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model_ds);
        assert!(
            model.is_err(),
            "reset_i should be state-dependent and must not depend on dudt_i"
        );
    }

    #[test]
    fn test_reset_requires_stop() {
        let text = "
        u_i {
            y = 1,
        }
        F_i {
            y,
        }
        reset_i {
            2 * y,
        }
        ";
        let model_ds = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model_ds);
        assert!(
            model.is_err(),
            "reset_i should require stop_i to also be defined"
        );
        let errs = model.unwrap_err();
        assert!(
            errs.has_error_contains("reset requires stop to also be defined"),
            "expected missing stop validation error"
        );
    }

    #[test]
    fn test_no_out() {
        let text = "
        u_i {
            y = 1,
        }
        F_i {
            y * (1 - y),
        }
        ";
        let model = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model).unwrap();
        assert!(model.out().is_none());
    }

    #[test]
    fn test_constants_and_input_dep() {
        let text = "
        in { r  = 1, }
        k { 1, }
        r2 { 2 * r }
        u_i {
            y = k,
        }
        F_i {
            r * y,
        }
        ";
        let model = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model).unwrap();
        assert_eq!(
            model
                .constant_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["k"]
        );
        assert_eq!(
            model
                .input_dep_defns()
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>(),
            ["r2"]
        );
    }

    #[test]
    fn test_sparse_layout() {
        let text = "
        u_i {
            y = 1,
        }
        r_ij {
            (0..3, 0..3): 1,
            (1..3, 0..2): 3,
        }
        b_ij {
            (0, 0): 1,
            (1, 0): 3,
            (1, 1): 1,
            (2, 1): 3,
            (2, 2): 1,
        }
        A_ij {
            (1, 0): 1, 
            (1, 1): 2,
        }
        b2_i {
            (0:2): 2,
        }
        r2_i { A_ij * b2_i }
        F_i {
            y,
        }
        ";
        let model = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("$name", &model).unwrap();
        let r = model
            .constant_defns()
            .iter()
            .find(|t| t.name() == "r")
            .unwrap();
        let b = model
            .constant_defns()
            .iter()
            .find(|t| t.name() == "b")
            .unwrap();
        for tensor in [r, b] {
            let layout = tensor.layout();
            assert_eq!(layout.shape()[0], 3);
            assert_eq!(layout.shape()[1], 3);
            assert_eq!(
                layout.indices().map(|i| i.to_string()).collect::<Vec<_>>(),
                vec!["[0, 0]", "[1, 0]", "[1, 1]", "[2, 1]", "[2, 2]"]
            );
            assert_eq!(layout.to_data_layout(), vec![0, 0, 1, 0, 1, 1, 2, 1, 2, 2]);
        }
        let r2 = model
            .constant_defns()
            .iter()
            .find(|t| t.name() == "r2")
            .unwrap();
        let layout = r2.layout();
        assert_eq!(layout.rank(), 1);
        assert_eq!(layout.shape()[0], 2);
        assert_eq!(
            layout.indices().map(|i| i.to_string()).collect::<Vec<_>>(),
            vec!["[1]"]
        );
        assert_eq!(layout.to_data_layout(), vec![1]);
        let translation = Translation::new(
            r.elmts()[0].expr_layout(),
            r.elmts()[0].layout(),
            r.elmts()[0].start(),
            r.layout_ptr(),
        );
        assert_eq!(translation.to_data_layout(), vec![0, 2, 4]);
        let translation = Translation::new(
            r.elmts()[1].expr_layout(),
            r.elmts()[1].layout(),
            r.elmts()[1].start(),
            r.layout_ptr(),
        );
        assert_eq!(translation.to_data_layout(), vec![1, 3]);
    }

    #[test]
    fn test_frostt_sparse_import_layout_and_constants() {
        let path = write_temp_tns(
            "sparse_import",
            "
            # 1-based FROSTT coordinates
            2 3 5.0
            1 1 2.0
            ",
        );
        let text = format!(
            "
            C_ij {{ (0:3, 0:3): read('{path}') }}
            zeros_i {{ (0:3): 0 }}
            u_i {{ 1, 1, 1 }}
            F_i {{ C_ij * u_j + zeros_i }}
            "
        );
        let ast = parse_ds_string(&text).unwrap();
        let model = DiscreteModel::build("test_frostt_sparse_import", &ast).unwrap();
        let c = model
            .constant_defns()
            .iter()
            .find(|t| t.name() == "C")
            .unwrap();
        assert_eq!(
            c.layout()
                .indices()
                .map(|i| i.to_string())
                .collect::<Vec<_>>(),
            vec!["[0, 0]", "[1, 2]"]
        );
        assert!(c.elmts()[0].has_values());

        let layout = DataLayout::new(&model).unwrap();
        assert_eq!(layout.get_tensor_constants("C").unwrap(), &[2.0, 5.0]);
    }

    #[test]
    fn test_frostt_sparse_import_validation_errors() {
        let duplicate = write_temp_tns(
            "sparse_import_duplicate",
            "
            1 1 2.0
            1 1 3.0
            ",
        );
        let bad_row = write_temp_tns("sparse_import_bad_row", "1 1 2 3.0");
        let bad_value = write_temp_tns("sparse_import_bad_value", "1 1 nope");
        let out_of_range = write_temp_tns("sparse_import_out_of_range", "1 3 2.0");
        let zero_coord = write_temp_tns("sparse_import_zero_coord", "0 1 2.0");
        let valid_vector = write_temp_tns("sparse_import_valid_vector", "1 2.0");
        let missing = std::env::temp_dir()
            .join(format!(
                "diffsl_sparse_import_missing_{}.tns",
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ))
            .to_string_lossy()
            .into_owned();
        let unsupported = std::env::temp_dir().join("diffsl_sparse_import_bad.mm");
        std::fs::write(&unsupported, "1 1 2.0").unwrap();

        let cases = [
            (
                format!("C_ij {{ (0:2, 0:2): read('{duplicate}') }} u_i {{ 1, 1 }} F_i {{ u_i }}"),
                "duplicate FROSTT coordinate",
            ),
            (
                format!("C_ij {{ (0:2, 0:2): read('{bad_row}') }} u_i {{ 1, 1 }} F_i {{ u_i }}"),
                "expected 3 fields",
            ),
            (
                format!("C_ij {{ (0:2, 0:2): read('{bad_value}') }} u_i {{ 1, 1 }} F_i {{ u_i }}"),
                "invalid FROSTT value",
            ),
            (
                format!(
                    "C_ij {{ (0:2, 0:2): read('{out_of_range}') }} u_i {{ 1, 1 }} F_i {{ u_i }}"
                ),
                "outside axis",
            ),
            (
                format!("C_ij {{ (0:2, 0:2): read('{zero_coord}') }} u_i {{ 1, 1 }} F_i {{ u_i }}"),
                "coordinates are 1-based",
            ),
            (
                format!(
                    "C_ij {{ (0:2, 0:2): read('{}') }} u_i {{ 1, 1 }} F_i {{ u_i }}",
                    unsupported.to_string_lossy()
                ),
                "unsupported sparse tensor file extension",
            ),
            (
                format!("C_ij {{ (0:2, 0:2): read('{missing}') }} u_i {{ 1, 1 }} F_i {{ u_i }}"),
                "failed to read sparse tensor file",
            ),
            (
                "C_ij { (0..2, 0..2): read('missing.tns') } u_i { 1, 1 } F_i { u_i }".to_string(),
                "explicit ':' ranges",
            ),
            (
                format!("u_i {{ (0:2): read('{valid_vector}') }} F_i {{ 1, 1 }}"),
                "compile-time constant tensors",
            ),
        ];

        for (text, expected) in cases {
            let ast = parse_ds_string(&text).unwrap();
            let err = DiscreteModel::build("test_frostt_sparse_import_errors", &ast).unwrap_err();
            assert!(
                err.has_error_contains(expected),
                "expected '{expected}' in '{}'",
                err.as_error_message(&text)
            );
        }
    }

    #[test]
    fn test_frostt_sparse_import_requires_constant_tensor() {
        let valid_vector = write_temp_tns("sparse_import_constant_check", "1 2.0");
        let cases = [
            (
                format!(
                    "A_i {{ (0:2): read('{valid_vector}'), (2): t }} u_i {{ 1, 1, 1 }} F_i {{ u_i }}"
                ),
                "time dependent",
            ),
            (
                format!(
                    "in {{ p = 1 }} A_i {{ (0:2): read('{valid_vector}'), (2): p }} u_i {{ 1, 1, 1 }} F_i {{ u_i }}"
                ),
                "input dependent",
            ),
            (
                format!(
                    "A_i {{ (0:2): read('{valid_vector}'), (2): N }} u_i {{ 1, 1, 1 }} F_i {{ u_i }}"
                ),
                "model dependent",
            ),
        ];

        for (text, dependency) in cases {
            let ast = parse_ds_string(&text).unwrap();
            let err =
                DiscreteModel::build("test_frostt_sparse_import_constant_check", &ast).unwrap_err();
            let message = err.as_error_message(&text);
            assert!(
                err.has_error_contains(
                    "read(...) imports can only define compile-time constant tensors"
                ) && err.has_error_contains("but 'A' is not constant"),
                "expected sparse import constness error for {dependency} tensor in '{message}'"
            );
        }
    }

    #[test]
    fn test_interp1d_basic() {
        let text = "
            xs_i { 0.0, 10.0, 20.0 }
            ys_i { 1.0, 5.0, 15.0 }
            u_i { z = 1 }
            F_i { interp1d(xs_i, ys_i, 5.0) }
        ";
        let model = parse_ds_string(text).unwrap();
        let discrete = DiscreteModel::build("$name", &model).unwrap();
        assert_eq!(discrete.constant_defns().len(), 2); // xs and ys are constants
        assert_eq!(discrete.rhs.elmts().len(), 1);
    }

    #[test]
    fn test_interp1d_batched() {
        let text = "
            xs_i { 0.0, 10.0, 20.0 }
            ys_i { 1.0, 5.0, 15.0 }
            q_j { 0.0, 15.0 }
            u_j { z = 1, w = 1 }
            F_j { interp1d(xs_i, ys_i, q_j) }
        ";
        let model = parse_ds_string(text).unwrap();
        let discrete = DiscreteModel::build("$name", &model).unwrap();
        assert_eq!(discrete.rhs.elmts().len(), 1);
        assert_eq!(discrete.state.elmts().len(), 2);
    }

    #[test]
    fn test_interp1d_sortedness_error() {
        let text = "
            xs_i { 10.0, 0.0, 20.0 }
            ys_i { 1.0, 5.0, 15.0 }
            u_i { z = 1 }
            F_i { interp1d(xs_i, ys_i, 5.0) }
        ";
        let model = parse_ds_string(text).unwrap();
        let discrete = DiscreteModel::build("$name", &model).unwrap();
        let err = DataLayout::new(&discrete).unwrap_err();
        assert!(
            err.has_error_contains("strictly increasing"),
            "expected sortedness error, got: {}",
            err
        );
    }

    #[test]
    fn test_interp1d_nonconstant_x() {
        let text = "
            in { a = 1 }
            u_i { z = 1 }
            F_i { interp1d(u_i, u_i, 5.0) }
        ";
        let model = parse_ds_string(text).unwrap();
        let err = DiscreteModel::build("$name", &model).unwrap_err();
        assert!(
            err.has_error_contains("compile-time constant"),
            "expected constant error in: {}",
            err.as_error_message(text)
        );
    }

    #[test]
    fn test_interp1d_table_dependencies() {
        let text = "
            in_i { (0:3): ys = 1, q = 0 }
            xs_i { 0.0, 1.0, 2.0 }
            u_i { a = 1, b = 2, c = 3 }
            r { interp1d(xs_i, 2 * ys_i, q) }
            F_i { r + interp1d(xs_i, u_i, u_i) }
        ";
        let model = parse_ds_string(text).unwrap();
        let mut discrete = DiscreteModel::build("$name", &model).unwrap();
        let all = |n: usize| (0..3).flat_map(move |i| (0..n).map(move |j| (i, j)));
        let mut input_deps = discrete.take_rhs_input_deps();
        input_deps.sort();
        assert_eq!(input_deps, all(4).collect::<Vec<_>>());
        let mut state_deps = discrete.take_rhs_state_deps();
        state_deps.sort();
        assert_eq!(state_deps, all(3).collect::<Vec<_>>());
    }

    #[test]
    fn test_interp1d_one_point() {
        let text = "
            xs_i { (0:1): 1.0 }
            u_i { z = 1 }
            F_i { interp1d(xs_i, xs_i, 5.0) }
        ";
        let model = parse_ds_string(text).unwrap();
        let err = DiscreteModel::build("$name", &model).unwrap_err();
        assert!(err.has_error_contains("at least 2 elements"), "{err}");
    }

    #[test]
    fn test_interp1d_shape_mismatch() {
        let text = "
            xs_i { 0.0, 10.0, 20.0 }
            ys_j { 1.0, 5.0 }
            u_i { z = 1 }
            F_i { interp1d(xs_i, ys_j, 5.0) }
        ";
        let model = parse_ds_string(text).unwrap();
        let err = DiscreteModel::build("$name", &model).unwrap_err();
        assert!(
            err.has_error_contains("cannot find index j"),
            "expected index mismatch error in: {}",
            err.as_error_message(text)
        );
    }
}
