//! Port of `pocket_tts/modules/text_conditioner.py`: a SentencePiece `.model` or a Hugging Face
//! `tokenizer.json`, picked from the config's `tokenizer` field or the file's suffix. Both load into
//! the pure-Rust `tokenizers` crate; see `sentencepiece.rs` for the `.model` reader.

use anyhow::{Result, bail};
use std::sync::Arc;

pub struct Tokenizer(tokenizers::Tokenizer);

impl Tokenizer {
    pub fn load(n_bins: usize, tokenizer_path: &str, kind: &str) -> Result<Self> {
        let is_json = kind == "tokenizers"
            || kind == "json"
            || tokenizer_path.split('@').next().unwrap().ends_with(".json");
        let local_path = crate::download::download_if_necessary(tokenizer_path)?;
        let tokenizer = if is_json {
            log::info!("Loading tokenizers json from {tokenizer_path}");
            tokenizers::Tokenizer::from_file(&local_path)
                .map_err(|e| anyhow::anyhow!("cannot load {}: {e}", local_path.display()))?
        } else {
            log::info!("Loading sentencepiece tokenizer from {tokenizer_path}");
            crate::sentencepiece::load(&local_path)?
        };
        let vocab_size = tokenizer.get_vocab_size(true);
        if vocab_size != n_bins {
            bail!("tokenizer has vocab size={vocab_size} but nbins={n_bins} was specified")
        }
        Ok(Self(tokenizer))
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        // `add_special_tokens` as in Python's `Tokenizer.encode` default.
        Ok(self
            .0
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.0.decode(ids, true).map_err(|e| anyhow::anyhow!("{e}"))
    }
}

/// The tokenizer as xn-ptts's flow LM holds it, shared with the text chunking.
pub struct SharedTokenizer(pub Arc<Tokenizer>);

impl ptts::Tokenizer for SharedTokenizer {
    fn encode(&self, text: &str) -> xn::Result<Vec<u32>> {
        self.0
            .encode(text)
            .map_err(|e| xn::Error::msg(format!("{e:#}")))
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        self.0
            .decode(tokens)
            .map_err(|e| xn::Error::msg(format!("{e:#}")))
    }
}
