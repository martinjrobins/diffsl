#[cfg(feature = "cranelift")]
pub mod cranelift;
#[cfg(feature = "external")]
pub mod external;
#[cfg(feature = "external_dynamic")]
pub mod external_dynamic;
#[cfg(any(feature = "external", feature = "external_dynamic"))]
pub(crate) mod external_interface;
#[cfg(feature = "llvm")]
pub mod llvm;
pub mod object;

pub mod compiler;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod functions;
pub mod interface;
pub mod lanes;
pub mod mmap;
pub mod module;
#[cfg(any(feature = "llvm", feature = "cuda"))]
pub mod ptx;
pub mod relocations;
pub mod scalar;
//pub mod serialize;

pub mod data_layout;
pub use data_layout::DataLayout;

pub mod translation;
pub use translation::{Translation, TranslationFrom, TranslationTo};
