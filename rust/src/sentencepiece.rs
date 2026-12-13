//! Reads a SentencePiece `.model` file into a [`tokenizers::Tokenizer`] that gives the same ids,
//! so the binary needs no C++ SentencePiece library.
//!
//! A `.model` file is a protobuf `ModelProto`. Only the fields that change how text is encoded are
//! read. A setting this reader can't reproduce is refused with an error, never approximated, since
//! different ids would change what the model says.

use anyhow::{Context, Result, bail, ensure};
use tokenizers::decoders::DecoderWrapper;
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::sequence::Sequence as DecoderSequence;
use tokenizers::decoders::strip::Strip;
use tokenizers::models::unigram::Unigram;
use tokenizers::normalizers::{
    NormalizerWrapper, Prepend, Replace, Sequence as NormalizerSequence,
};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::digits::Digits;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizerSequence;

/// SentencePiece's visible space, which stands for a space in its pieces.
const SPACE: char = '\u{2581}';

/// `TrainerSpec.model_type` for a unigram model.
const UNIGRAM: u64 = 1;

/// The parts of a `ModelProto` that decide how text becomes ids.
#[derive(Debug, PartialEq)]
pub struct Model {
    pub pieces: Vec<(String, f32)>,
    pub model_type: u64,
    pub unk_id: u64,
    pub byte_fallback: bool,
    pub split_digits: bool,
    pub treat_whitespace_as_suffix: bool,
    pub normalizer: String,
    pub precompiled_charsmap: usize,
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub escape_whitespaces: bool,
    pub has_denormalizer: bool,
}

impl Model {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut m = Model {
            pieces: Vec::new(),
            // Defaults from sentencepiece_model.proto.
            model_type: UNIGRAM,
            unk_id: 0,
            byte_fallback: false,
            split_digits: false,
            treat_whitespace_as_suffix: false,
            normalizer: String::new(),
            precompiled_charsmap: 0,
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
            has_denormalizer: false,
        };
        for field in Fields(bytes) {
            match field? {
                (1, Value::Bytes(b)) => m.pieces.push(piece(b)?),
                (2, Value::Bytes(b)) => {
                    for field in Fields(b) {
                        match field? {
                            (3, Value::Varint(v)) => m.model_type = v,
                            (24, Value::Varint(v)) => m.treat_whitespace_as_suffix = v != 0,
                            (25, Value::Varint(v)) => m.split_digits = v != 0,
                            (35, Value::Varint(v)) => m.byte_fallback = v != 0,
                            (40, Value::Varint(v)) => m.unk_id = v,
                            _ => {}
                        }
                    }
                }
                (3, Value::Bytes(b)) => {
                    for field in Fields(b) {
                        match field? {
                            (1, Value::Bytes(s)) => m.normalizer = String::from_utf8(s.to_vec())?,
                            (2, Value::Bytes(s)) => m.precompiled_charsmap = s.len(),
                            (3, Value::Varint(v)) => m.add_dummy_prefix = v != 0,
                            (4, Value::Varint(v)) => m.remove_extra_whitespaces = v != 0,
                            (5, Value::Varint(v)) => m.escape_whitespaces = v != 0,
                            _ => {}
                        }
                    }
                }
                (5, _) => m.has_denormalizer = true,
                _ => {}
            }
        }
        Ok(m)
    }

    /// A tokenizer that encodes and decodes as SentencePiece does with this model.
    pub fn tokenizer(&self) -> Result<tokenizers::Tokenizer> {
        ensure!(
            self.model_type == UNIGRAM,
            "only unigram SentencePiece models are supported, not type {}",
            self.model_type
        );
        ensure!(
            self.precompiled_charsmap == 0 && matches!(self.normalizer.as_str(), "" | "identity"),
            "SentencePiece normalization rules ({}) are not supported",
            self.normalizer
        );
        ensure!(
            !self.remove_extra_whitespaces,
            "SentencePiece's remove_extra_whitespaces is not supported"
        );
        ensure!(
            self.escape_whitespaces,
            "SentencePiece models that keep plain spaces are not supported"
        );
        ensure!(
            !self.treat_whitespace_as_suffix,
            "SentencePiece's treat_whitespace_as_suffix is not supported"
        );
        ensure!(
            !self.has_denormalizer,
            "SentencePiece denormalization rules are not supported"
        );
        ensure!(
            !self.pieces.is_empty(),
            "the SentencePiece model has no pieces"
        );

        let vocab = self
            .pieces
            .iter()
            .map(|(p, s)| (p.clone(), f64::from(*s)))
            .collect();
        let unk = usize::try_from(self.unk_id)?;
        let model = Unigram::from(vocab, Some(unk), self.byte_fallback)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut tok = tokenizers::Tokenizer::new(model);

        // SentencePiece puts a space before the text even when it already starts with one, so the
        // dummy prefix is added here, not by Metaspace (which skips it in that case).
        let mut norm: Vec<NormalizerWrapper> = Vec::new();
        if self.add_dummy_prefix {
            norm.push(Prepend::new(SPACE.to_string()).into());
        }
        norm.push(
            Replace::new(" ", SPACE.to_string())
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .into(),
        );
        tok.with_normalizer(Some(NormalizerSequence::new(norm)))
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut pre: Vec<PreTokenizerWrapper> =
            vec![Metaspace::new(SPACE, PrependScheme::Never, true).into()];
        if self.split_digits {
            pre.push(Digits::new(true).into());
        }
        tok.with_pre_tokenizer(Some(PreTokenizerSequence::new(pre)));

        let mut dec: Vec<DecoderWrapper> = vec![
            Replace::new(SPACE.to_string(), " ")
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
        ];
        if self.add_dummy_prefix {
            dec.push(Strip::new(' ', 1, 0).into());
        }
        tok.with_decoder(Some(DecoderSequence::new(dec)));
        Ok(tok)
    }
}

/// Loads a SentencePiece `.model` file as a tokenizer.
pub fn load(path: &std::path::Path) -> Result<tokenizers::Tokenizer> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    Model::parse(&bytes)
        .and_then(|m| m.tokenizer())
        .with_context(|| format!("cannot load SentencePiece model {}", path.display()))
}

fn piece(bytes: &[u8]) -> Result<(String, f32)> {
    let (mut text, mut score) = (None, 0.0);
    for field in Fields(bytes) {
        match field? {
            (1, Value::Bytes(b)) => text = Some(String::from_utf8(b.to_vec())?),
            (2, Value::Fixed32(v)) => score = f32::from_bits(v),
            _ => {}
        }
    }
    Ok((text.context("a SentencePiece piece has no text")?, score))
}

enum Value<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// The fields of one protobuf message, in order.
struct Fields<'a>(&'a [u8]);

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Value<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() {
            return None;
        }
        let item = self.field();
        if item.is_err() {
            self.0 = &[];
        }
        Some(item)
    }
}

impl<'a> Fields<'a> {
    fn field(&mut self) -> Result<(u64, Value<'a>)> {
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Value::Fixed64
            }
            2 => {
                let len = usize::try_from(self.varint()?)?;
                Value::Bytes(self.take(len)?)
            }
            5 => Value::Fixed32(u32::from_le_bytes(self.take(4)?.try_into()?)),
            t => bail!("unsupported protobuf wire type {t}"),
        };
        Ok((key >> 3, value))
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self
                .0
                .split_first()
                .context("truncated SentencePiece model")?;
            self.0 = rest;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("malformed varint in SentencePiece model")
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "truncated SentencePiece model");
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a protobuf varint.
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn bytes(out: &mut Vec<u8>, field: u64, b: &[u8]) {
        varint(out, field << 3 | 2);
        varint(out, b.len() as u64);
        out.extend_from_slice(b);
    }

    fn flag(out: &mut Vec<u8>, field: u64, v: u64) {
        varint(out, field << 3);
        varint(out, v);
    }

    /// A small model: `<unk>`, the 256 byte pieces, and a few words.
    fn model(normalizer: impl Fn(&mut Vec<u8>)) -> Vec<u8> {
        let mut out = Vec::new();
        let mut pieces: Vec<(String, f32, u64)> = vec![("<unk>".into(), 0.0, 2)];
        pieces.extend((0..=255u8).map(|b| (format!("<0x{b:02X}>"), 0.0, 6)));
        for (p, s) in [
            ("\u{2581}", -2.0),
            ("\u{2581}hi", -1.0),
            ("\u{2581}there", -1.5),
            ("h", -4.0),
            ("i", -4.0),
            ("1", -3.0),
            ("2", -3.0),
            ("12", -0.5),
        ] {
            pieces.push((p.into(), s, 1));
        }
        for (p, s, t) in pieces {
            let mut m = Vec::new();
            bytes(&mut m, 1, p.as_bytes());
            varint(&mut m, 2 << 3 | 5);
            m.extend_from_slice(&s.to_le_bytes());
            flag(&mut m, 3, t);
            bytes(&mut out, 1, &m);
        }
        let mut trainer = Vec::new();
        flag(&mut trainer, 3, UNIGRAM);
        flag(&mut trainer, 25, 1);
        flag(&mut trainer, 35, 1);
        bytes(&mut out, 2, &trainer);
        let mut norm = Vec::new();
        normalizer(&mut norm);
        bytes(&mut out, 3, &norm);
        out
    }

    fn plain(norm: &mut Vec<u8>) {
        bytes(norm, 1, b"identity");
        flag(norm, 4, 0);
    }

    #[test]
    fn reads_the_settings_and_pieces() {
        let m = Model::parse(&model(plain)).unwrap();
        assert_eq!(m.pieces.len(), 1 + 256 + 8);
        assert_eq!(m.pieces[258], ("\u{2581}hi".to_string(), -1.0));
        assert!(
            m.byte_fallback && m.split_digits && m.add_dummy_prefix && !m.remove_extra_whitespaces
        );
        assert_eq!(m.normalizer, "identity");
    }

    #[test]
    fn encodes_like_sentencepiece() {
        let tok = Model::parse(&model(plain)).unwrap().tokenizer().unwrap();
        let ids = |s: &str| tok.encode(s, true).unwrap().get_ids().to_vec();
        // "▁hi" "▁there"
        assert_eq!(ids("hi there"), [258, 259]);
        // The dummy prefix comes on top of a leading space: "▁" "▁hi".
        assert_eq!(ids(" hi"), [257, 258]);
        // Digits are split one by one even though "12" is a piece; "é" falls back to its bytes.
        assert_eq!(ids("12"), [257, 262, 263]);
        assert_eq!(ids("é"), [257, 1 + 0xC3, 1 + 0xA9]);
        assert_eq!(
            tok.decode(&ids(" hi there é"), true).unwrap(),
            " hi there é"
        );
    }

    #[test]
    fn refuses_what_it_cannot_reproduce() {
        let tidy = |n: &mut Vec<u8>| bytes(n, 1, b"identity");
        assert!(Model::parse(&model(tidy)).unwrap().tokenizer().is_err());
        let nfkc = |n: &mut Vec<u8>| {
            bytes(n, 1, b"nmt_nfkc");
            bytes(n, 2, &[1, 2, 3]);
            flag(n, 4, 0);
        };
        assert!(Model::parse(&model(nfkc)).unwrap().tokenizer().is_err());
    }

    /// Checks a released `.model` against ids the C++ SentencePiece library gave for the same text
    /// (`tests/data/sentencepiece_golden.jsonl`). CI downloads the model and sets
    /// `POCKET_TTS_SPM_MODEL`; `POCKET_TTS_SPM_GOLDEN` points at another golden file.
    #[test]
    fn matches_sentencepiece_on_the_released_model() {
        #[derive(serde::Deserialize)]
        struct Case {
            text: String,
            ids: Vec<u32>,
            decoded: String,
        }
        let Ok(model) = std::env::var("POCKET_TTS_SPM_MODEL") else {
            eprintln!("skipped: set POCKET_TTS_SPM_MODEL to a SentencePiece tokenizer.model");
            return;
        };
        let golden = std::env::var("POCKET_TTS_SPM_GOLDEN").unwrap_or_else(|_| {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/sentencepiece_golden.jsonl"
            )
            .to_string()
        });
        let tok = load(std::path::Path::new(&model)).unwrap();
        let (mut cases, mut wrong) = (0, Vec::new());
        for line in std::fs::read_to_string(&golden).unwrap().lines() {
            let case: Case = serde_json::from_str(line).unwrap();
            cases += 1;
            let ids = tok
                .encode(case.text.as_str(), true)
                .unwrap()
                .get_ids()
                .to_vec();
            let decoded = tok.decode(&case.ids, true).unwrap();
            if ids != case.ids || decoded != case.decoded {
                wrong.push(format!(
                    "{:?}: ids {:?} want {:?}, decoded {decoded:?} want {:?}",
                    case.text, ids, case.ids, case.decoded
                ));
            }
        }
        assert!(cases > 1000, "only {cases} cases in {golden}");
        assert!(
            wrong.is_empty(),
            "{} of {cases} differ, first: {}",
            wrong.len(),
            wrong[..wrong.len().min(5)].join("\n")
        );
    }

    #[test]
    fn rejects_truncated_files() {
        let m = model(plain);
        assert!(Model::parse(&m[..m.len() - 3]).is_err());
    }
}
