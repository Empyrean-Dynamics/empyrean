//! A small column table, written as parquet, JSON or CSV.
//!
//! The commands whose results the library hands back as typed rows
//! (encounter points, impact probabilities, B-planes, visibility, plans) put
//! them in this shape and write them with one function, so the three
//! formats carry the same columns, the same names and the same nulls.
//!
//! * Parquet: one typed column each, `large_string` for text (as the Python
//!   tables), `float64`, `int64`, `uint64`, `bool`, and `large_list<float64>`
//!   or `large_list<large_string>` for a list. A null is a null.
//! * JSON: an array with one object per row, every column present; a null,
//!   and a number JSON has no literal for (NaN, infinity), is `null`.
//! * CSV: a header, then one line per row; a null is an empty field and a
//!   non-finite number is spelled `NaN`, `inf` or `-inf`, as the writers
//!   that go through the C interface spell them. A list is its JSON text.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, LargeListBuilder, LargeStringArray,
    LargeStringBuilder, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;

use super::output::OutputFormat;
use super::status::json_escape;

/// One column of a [`Table`].
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    Str(Vec<Option<String>>),
    F64(Vec<Option<f64>>),
    I64(Vec<Option<i64>>),
    U64(Vec<Option<u64>>),
    Bool(Vec<Option<bool>>),
    ListF64(Vec<Option<Vec<f64>>>),
    ListStr(Vec<Option<Vec<String>>>),
}

impl Column {
    pub fn len(&self) -> usize {
        match self {
            Self::Str(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::ListF64(v) => v.len(),
            Self::ListStr(v) => v.len(),
        }
    }

    fn data_type(&self) -> DataType {
        let item = |t| DataType::LargeList(Arc::new(Field::new("item", t, true)));
        match self {
            Self::Str(_) => DataType::LargeUtf8,
            Self::F64(_) => DataType::Float64,
            Self::I64(_) => DataType::Int64,
            Self::U64(_) => DataType::UInt64,
            Self::Bool(_) => DataType::Boolean,
            Self::ListF64(_) => item(DataType::Float64),
            Self::ListStr(_) => item(DataType::LargeUtf8),
        }
    }

    fn to_arrow(&self) -> ArrayRef {
        match self {
            Self::Str(v) => Arc::new(LargeStringArray::from(v.clone())),
            Self::F64(v) => Arc::new(Float64Array::from(v.clone())),
            Self::I64(v) => Arc::new(Int64Array::from(v.clone())),
            Self::U64(v) => Arc::new(UInt64Array::from(v.clone())),
            Self::Bool(v) => Arc::new(BooleanArray::from(v.clone())),
            Self::ListF64(v) => {
                let mut b = LargeListBuilder::new(arrow::array::Float64Builder::new());
                for row in v {
                    match row {
                        Some(xs) => {
                            xs.iter().for_each(|x| b.values().append_value(*x));
                            b.append(true);
                        }
                        None => b.append(false),
                    }
                }
                Arc::new(b.finish())
            }
            Self::ListStr(v) => {
                let mut b = LargeListBuilder::new(LargeStringBuilder::new());
                for row in v {
                    match row {
                        Some(xs) => {
                            xs.iter().for_each(|x| b.values().append_value(x));
                            b.append(true);
                        }
                        None => b.append(false),
                    }
                }
                Arc::new(b.finish())
            }
        }
    }

    /// The JSON text of one row of this column.
    fn json(&self, i: usize) -> String {
        match self {
            Self::Str(v) => v[i]
                .as_ref()
                .map_or("null".into(), |s| format!("\"{}\"", json_escape(s))),
            Self::F64(v) => v[i].map_or("null".into(), json_number),
            Self::I64(v) => v[i].map_or("null".into(), |x| x.to_string()),
            Self::U64(v) => v[i].map_or("null".into(), |x| x.to_string()),
            Self::Bool(v) => v[i].map_or("null".into(), |x| x.to_string()),
            Self::ListF64(v) => v[i].as_ref().map_or("null".into(), |xs| {
                format!(
                    "[{}]",
                    xs.iter()
                        .map(|x| json_number(*x))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }),
            Self::ListStr(v) => v[i].as_ref().map_or("null".into(), |xs| {
                format!(
                    "[{}]",
                    xs.iter()
                        .map(|x| format!("\"{}\"", json_escape(x)))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }),
        }
    }

    /// The CSV field of one row of this column.
    fn csv(&self, i: usize) -> String {
        match self {
            Self::Str(v) => v[i].as_deref().map_or(String::new(), csv_quote),
            Self::F64(v) => v[i].map_or(String::new(), csv_number),
            Self::I64(v) => v[i].map_or(String::new(), |x| x.to_string()),
            Self::U64(v) => v[i].map_or(String::new(), |x| x.to_string()),
            Self::Bool(v) => v[i].map_or(String::new(), |x| x.to_string()),
            Self::ListF64(_) | Self::ListStr(_) => {
                let j = self.json(i);
                if j == "null" {
                    String::new()
                } else {
                    csv_quote(&j)
                }
            }
        }
    }
}

fn json_number(x: f64) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "null".to_string()
    }
}

fn csv_number(x: f64) -> String {
    if x.is_nan() {
        "NaN".to_string()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.to_string()
    } else {
        format!("{x}")
    }
}

fn csv_quote(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Named columns of one length.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Table {
    pub names: Vec<String>,
    pub columns: Vec<Column>,
}

impl Table {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a column.
    pub fn with(mut self, name: &str, column: Column) -> Self {
        self.names.push(name.to_string());
        self.columns.push(column);
        self
    }

    pub fn num_rows(&self) -> usize {
        self.columns.first().map_or(0, Column::len)
    }

    /// Every column the same length, or a panic: a table built unevenly is a
    /// defect of the builder, never of the data.
    fn check(&self) {
        let n = self.num_rows();
        for (name, c) in self.names.iter().zip(&self.columns) {
            assert_eq!(c.len(), n, "column {name} has {} rows, not {n}", c.len());
        }
    }

    fn record_batch(&self) -> Result<RecordBatch> {
        let fields: Vec<Field> = self
            .names
            .iter()
            .zip(&self.columns)
            .map(|(n, c)| Field::new(n, c.data_type(), true))
            .collect();
        let arrays: Vec<ArrayRef> = self.columns.iter().map(Column::to_arrow).collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
            .context("could not assemble the table")
    }

    fn to_json(&self) -> String {
        let n = self.num_rows();
        let mut out = String::from("[\n");
        for i in 0..n {
            out.push_str("  {");
            for (k, (name, c)) in self.names.iter().zip(&self.columns).enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("\"{}\": {}", json_escape(name), c.json(i)));
            }
            out.push('}');
            out.push_str(if i + 1 < n { ",\n" } else { "\n" });
        }
        out.push_str("]\n");
        out
    }

    fn to_csv(&self) -> String {
        let mut out = self
            .names
            .iter()
            .map(|n| csv_quote(n))
            .collect::<Vec<_>>()
            .join(",");
        out.push('\n');
        for i in 0..self.num_rows() {
            let row: Vec<String> = self.columns.iter().map(|c| c.csv(i)).collect();
            out.push_str(&row.join(","));
            out.push('\n');
        }
        out
    }

    /// Write the table as `<dir>/<stem>.<ext>`, creating the directory.
    pub fn write(&self, dir: &Path, stem: &str, fmt: OutputFormat) -> Result<()> {
        self.check();
        std::fs::create_dir_all(dir).context("failed to create output directory")?;
        let ext = match fmt {
            OutputFormat::Parquet => "parquet",
            OutputFormat::Json => "json",
            OutputFormat::Csv => "csv",
        };
        let path = dir.join(format!("{stem}.{ext}"));
        match fmt {
            OutputFormat::Parquet => {
                let batch = self.record_batch()?;
                let file = File::create(&path)
                    .with_context(|| format!("failed to write {}", path.display()))?;
                let mut w = ArrowWriter::try_new(file, batch.schema(), None)
                    .with_context(|| format!("failed to write {}", path.display()))?;
                w.write(&batch)
                    .with_context(|| format!("failed to write {}", path.display()))?;
                w.close()
                    .with_context(|| format!("failed to write {}", path.display()))?;
            }
            OutputFormat::Json => std::fs::write(&path, self.to_json())
                .with_context(|| format!("failed to write {}", path.display()))?,
            OutputFormat::Csv => std::fs::write(&path, self.to_csv())
                .with_context(|| format!("failed to write {}", path.display()))?,
        }
        eprintln!("  {} ({} rows)", path.display(), self.num_rows());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Table {
        Table::new()
            .with("name", Column::Str(vec![Some("a,b".into()), None]))
            .with("x", Column::F64(vec![Some(0.1), Some(f64::NAN)]))
            .with("n", Column::U64(vec![Some(3), None]))
            .with("flag", Column::Bool(vec![Some(true), Some(false)]))
            .with("v", Column::ListF64(vec![Some(vec![1.0, 2.5]), None]))
            .with(
                "notes",
                Column::ListStr(vec![Some(vec!["a\"b".into()]), Some(vec![])]),
            )
    }

    #[test]
    fn json_has_every_column_and_nulls_what_json_cannot_say() {
        let j = sample().to_json();
        assert!(j.contains("\"name\": \"a,b\""), "{j}");
        assert!(j.contains("\"x\": null"), "{j}");
        assert!(j.contains("\"n\": null"), "{j}");
        assert!(j.contains("\"v\": [1,2.5]"), "{j}");
    }

    #[test]
    fn csv_quotes_and_spells_non_finite_numbers() {
        let c = sample().to_csv();
        let mut lines = c.lines();
        assert_eq!(lines.next(), Some("name,x,n,flag,v,notes"));
        assert_eq!(
            lines.next(),
            Some("\"a,b\",0.1,3,true,\"[1,2.5]\",\"[\"\"a\\\"\"b\"\"]\"")
        );
        assert_eq!(lines.next(), Some(",NaN,,false,,[]"));
    }

    #[test]
    fn parquet_types_follow_the_columns() {
        let b = sample().record_batch().unwrap();
        let types: Vec<String> = b
            .schema()
            .fields()
            .iter()
            .map(|f| f.data_type().to_string())
            .collect();
        assert_eq!(types[0], "LargeUtf8");
        assert_eq!(types[2], "UInt64");
        assert_eq!(types[3], "Boolean");
        assert!(types[4].starts_with("LargeList"), "{types:?}");
        assert_eq!(types[5], "LargeList(LargeUtf8)");
        assert_eq!(b.num_rows(), 2);
    }
}
