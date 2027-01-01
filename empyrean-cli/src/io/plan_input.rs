//! The candidate observations of `empyrean plan`: a CSV file, one row per
//! observation.
//!
//! The columns are `kind` (`optical` or `radar`), `epoch_mjd`, `scale`
//! (`utc` or `tdb`), `station` and, for an optical row, `sigma_ra_arcsec` and
//! `sigma_dec_arcsec`; for a radar row `receive_station`, `mode`
//! (`delay`, `doppler` or `both`), `bandwidth_hz`, `freq_resolution_hz` and
//! `snr`. A column the row's kind does not use must be empty. A missing
//! required value, a column that is not here and a value out of range are each
//! refused with the line, the row and the column, before the engine is
//! touched.
//!
//! An optical row may also state the star `catalog` the observation will be
//! reduced with (its ADES `astCat` code, `Gaia3` when the cell is empty;
//! `none` states no catalog) and the MPC `program` code (two characters, such
//! as `02`; empty states none). A radar row leaves both empty. A catalog the
//! MPC's list does not name is refused by the engine, by name, with the
//! candidate.

use std::path::Path;

use anyhow::{Context, Result, bail};
use csv::StringRecord;
use empyrean::{
    DEFAULT_PLANNED_CATALOG, Epoch, PlannedObservation, RadarMode, RadarPlanSpec, RadarStation,
    TimeScale,
};

/// Every column the file may have, in the order the documentation gives them.
const COLUMNS: [&str; 13] = [
    "kind",
    "epoch_mjd",
    "scale",
    "station",
    "sigma_ra_arcsec",
    "sigma_dec_arcsec",
    "receive_station",
    "mode",
    "bandwidth_hz",
    "freq_resolution_hz",
    "snr",
    "catalog",
    "program",
];

const ALWAYS: [&str; 4] = ["kind", "epoch_mjd", "scale", "station"];
const OPTICAL_ONLY: [&str; 4] = ["sigma_ra_arcsec", "sigma_dec_arcsec", "catalog", "program"];
const RADAR_ONLY: [&str; 5] = [
    "receive_station",
    "mode",
    "bandwidth_hz",
    "freq_resolution_hz",
    "snr",
];

/// Read the candidate file.
pub fn read_plan(path: &Path) -> Result<Vec<PlannedObservation>> {
    let file = path.display();
    let reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .flexible(false)
        .from_path(path)
        .with_context(|| format!("--observations: failed to read {file}"))?;
    parse_plan(reader).with_context(|| format!("--observations {file}"))
}

pub fn parse_plan<R: std::io::Read>(mut reader: csv::Reader<R>) -> Result<Vec<PlannedObservation>> {
    let header: Vec<String> = reader
        .headers()
        .context("the header line could not be read")?
        .iter()
        .map(str::to_string)
        .collect();
    for (i, name) in header.iter().enumerate() {
        if !COLUMNS.contains(&name.as_str()) {
            bail!(
                "line 1, column {name:?}: unknown column; the columns are {}",
                COLUMNS.join(", ")
            );
        }
        if header[..i].contains(name) {
            bail!("line 1, column {name:?}: the column is given twice");
        }
    }
    for name in ALWAYS {
        if !header.iter().any(|h| h == name) {
            bail!("line 1: the required column {name:?} is missing");
        }
    }
    let mut planned = Vec::new();
    for (n, record) in reader.records().enumerate() {
        let record = record.with_context(|| format!("row {}", n + 1))?;
        let line = record.position().map_or(n + 2, |p| p.line() as usize);
        let row = Row {
            header: &header,
            record: &record,
            line,
            number: n + 1,
        };
        planned.push(row.planned()?);
    }
    if planned.is_empty() {
        bail!("the file has a header and no row; a plan needs at least one candidate");
    }
    Ok(planned)
}

struct Row<'a> {
    header: &'a [String],
    record: &'a StringRecord,
    line: usize,
    number: usize,
}

impl Row<'_> {
    fn at(&self, column: &str) -> String {
        format!("line {}, row {}, column {column:?}", self.line, self.number)
    }

    /// The cell, empty when the column is absent or blank.
    fn cell(&self, column: &str) -> &str {
        self.header
            .iter()
            .position(|h| h == column)
            .and_then(|i| self.record.get(i))
            .unwrap_or("")
    }

    fn required(&self, column: &str) -> Result<&str> {
        let v = self.cell(column);
        if v.is_empty() {
            bail!("{}: a value is required", self.at(column));
        }
        Ok(v)
    }

    fn number(&self, column: &str, positive: bool) -> Result<f64> {
        let v = self.required(column)?;
        let x: f64 = v
            .parse()
            .map_err(|_| anyhow::anyhow!("{}: {v:?} is not a number", self.at(column)))?;
        if !x.is_finite() || (positive && x <= 0.0) {
            bail!(
                "{}: {v:?} must be a finite number{}",
                self.at(column),
                if positive { " greater than zero" } else { "" }
            );
        }
        Ok(x)
    }

    fn must_be_empty(&self, columns: &[&str], kind: &str) -> Result<()> {
        for column in columns {
            let v = self.cell(column);
            if !v.is_empty() {
                bail!(
                    "{}: {v:?} given on a {kind} row, which does not use this column; leave it \
                     empty",
                    self.at(column)
                );
            }
        }
        Ok(())
    }

    fn station(&self, column: &str) -> Result<RadarStation> {
        let v = self.required(column)?;
        match v {
            "goldstone_dss14" => Ok(RadarStation::GoldstoneDSS14),
            "green_bank" => Ok(RadarStation::GreenBank),
            "arecibo" => Ok(RadarStation::Arecibo),
            other => bail!(
                "{}: {other:?} is not a radar station (goldstone_dss14, green_bank, arecibo)",
                self.at(column)
            ),
        }
    }

    fn planned(&self) -> Result<PlannedObservation> {
        let kind = self.required("kind")?;
        let mjd = self.number("epoch_mjd", false)?;
        let scale = match self.required("scale")? {
            "utc" => TimeScale::UTC,
            "tdb" => TimeScale::TDB,
            other => bail!(
                "{}: {other:?} is not a time scale (utc, tdb)",
                self.at("scale")
            ),
        };
        let epoch = Epoch::new(mjd, scale);
        let station = self.required("station")?;
        match kind {
            "optical" => {
                self.must_be_empty(&RADAR_ONLY, "optical")?;
                let sigma = [
                    self.number("sigma_ra_arcsec", true)?,
                    self.number("sigma_dec_arcsec", true)?,
                ];
                let catalog = match self.cell("catalog") {
                    "" => Some(DEFAULT_PLANNED_CATALOG.to_string()),
                    c if c.eq_ignore_ascii_case("none") => None,
                    c => Some(c.to_string()),
                };
                let program = match self.cell("program") {
                    "" => None,
                    p => Some(p.to_string()),
                };
                Ok(PlannedObservation::optical(station, sigma, epoch)
                    .with_catalog(catalog)
                    .with_program(program))
            }
            "radar" => {
                self.must_be_empty(&OPTICAL_ONLY, "radar")?;
                let transmit = self.station("station")?;
                let receive = self.station("receive_station")?;
                let mode = match self.required("mode")? {
                    "delay" => RadarMode::Delay,
                    "doppler" => RadarMode::Doppler,
                    "both" => RadarMode::Both,
                    other => bail!(
                        "{}: {other:?} is not a radar mode (delay, doppler, both)",
                        self.at("mode")
                    ),
                };
                // Only the modes that use a waveform number take it; the
                // other column is empty, and the library's value stands.
                let uses_delay = matches!(mode, RadarMode::Delay | RadarMode::Both);
                let uses_doppler = matches!(mode, RadarMode::Doppler | RadarMode::Both);
                let bandwidth = if uses_delay {
                    self.number("bandwidth_hz", true)?
                } else {
                    self.must_be_empty(&["bandwidth_hz"], "doppler-only radar")?;
                    0.0
                };
                let resolution = if uses_doppler {
                    self.number("freq_resolution_hz", true)?
                } else {
                    self.must_be_empty(&["freq_resolution_hz"], "delay-only radar")?;
                    0.0
                };
                // The file has no column for the target's properties, so the
                // link budget cannot run: the SNR is given.
                let snr = self.number("snr", true)?;
                Ok(PlannedObservation::radar(
                    RadarPlanSpec::given(transmit, receive, mode, bandwidth, resolution, snr),
                    epoch,
                ))
            }
            other => bail!(
                "{}: {other:?} is not a kind of observation (optical, radar)",
                self.at("kind")
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Result<Vec<PlannedObservation>> {
        parse_plan(
            csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(text.as_bytes()),
        )
    }

    fn refusal(text: &str) -> String {
        format!("{:#}", read(text).unwrap_err())
    }

    const HEAD: &str = "kind,epoch_mjd,scale,station,sigma_ra_arcsec,sigma_dec_arcsec,\
                        receive_station,mode,bandwidth_hz,freq_resolution_hz,snr\n";

    #[test]
    fn optical_and_radar_rows_read() {
        let rows = read(&format!(
            "{HEAD}optical,61100.5,utc,F51,0.2,0.3,,,,,\n\
             radar,61101,tdb,goldstone_dss14,,,goldstone_dss14,both,1e6,0.1,50\n"
        ))
        .unwrap();
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn catalog_and_program_read_on_an_optical_row_and_default_when_empty() {
        let rows = read(
            "kind,epoch_mjd,scale,station,sigma_ra_arcsec,sigma_dec_arcsec,catalog,program\n\
             optical,61100,utc,G83,0.2,0.2,UCAC4,02\n\
             optical,61101,utc,G83,0.2,0.2,,\n\
             optical,61102,utc,G83,0.2,0.2,none,\n",
        )
        .unwrap();
        let pairs: Vec<(Option<String>, Option<String>)> = rows
            .iter()
            .map(|p| match &p.kind {
                empyrean::PlannedObservationKind::Optical {
                    catalog, program, ..
                } => (catalog.clone(), program.clone()),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(
            pairs,
            [
                (Some("UCAC4".into()), Some("02".into())),
                (Some(DEFAULT_PLANNED_CATALOG.into()), None),
                (None, None),
            ]
        );
    }

    #[test]
    fn a_radar_row_refuses_a_catalog() {
        let e = refusal(
            "kind,epoch_mjd,scale,station,receive_station,mode,bandwidth_hz,freq_resolution_hz,snr,catalog\n\
             radar,61100,utc,goldstone_dss14,goldstone_dss14,both,1e6,0.1,50,Gaia3\n",
        );
        assert!(
            e.contains("column \"catalog\": \"Gaia3\" given on a radar row"),
            "{e}"
        );
    }

    #[test]
    fn a_file_may_leave_out_the_columns_no_row_uses() {
        let rows =
            read("kind,epoch_mjd,scale,station,sigma_ra_arcsec,sigma_dec_arcsec\noptical,61100,utc,F51,1,1\n")
                .unwrap();
        assert_eq!(rows.len(), 1);
    }

    #[test]
    fn each_refusal_names_the_line_the_row_and_the_column() {
        for (body, needle) in [
            (
                "optical,61100,utc,F51,,0.3,,,,,\n",
                "line 2, row 1, column \"sigma_ra_arcsec\": a value is required",
            ),
            (
                "optical,61100,utc,F51,0.2,0.3,,,,,50\n",
                "column \"snr\": \"50\" given on a optical row",
            ),
            (
                "optical,61100,utc,F51,-1,0.3,,,,,\n",
                "column \"sigma_ra_arcsec\": \"-1\" must be a finite number greater than zero",
            ),
            (
                "optical,x,utc,F51,0.2,0.3,,,,,\n",
                "column \"epoch_mjd\": \"x\" is not a number",
            ),
            (
                "optical,61100,gps,F51,0.2,0.3,,,,,\n",
                "column \"scale\": \"gps\" is not a time scale",
            ),
            (
                "lidar,61100,utc,F51,0.2,0.3,,,,,\n",
                "column \"kind\": \"lidar\" is not a kind",
            ),
            (
                "radar,61100,utc,goldstone_dss14,0.2,,goldstone_dss14,both,1e6,0.1,50\n",
                "column \"sigma_ra_arcsec\": \"0.2\" given on a radar row",
            ),
            (
                "radar,61100,utc,goldstone_dss14,,,goldstone_dss14,both,1e6,0.1,\n",
                "column \"snr\": a value is required",
            ),
            (
                "radar,61100,utc,goldstone_dss14,,,goldstone_dss14,both,0,0.1,5\n",
                "column \"bandwidth_hz\": \"0\" must be a finite number greater than zero",
            ),
            (
                "radar,61100,utc,goldstone_dss14,,,goldstone_dss14,delay,1e6,0.1,5\n",
                "column \"freq_resolution_hz\": \"0.1\" given on a delay-only radar row",
            ),
            (
                "radar,61100,utc,goldstone_dss14,,,goldstone_dss14,spin,1e6,0.1,5\n",
                "column \"mode\": \"spin\" is not a radar mode",
            ),
            (
                "radar,61100,utc,dsn,,,goldstone_dss14,both,1e6,0.1,5\n",
                "column \"station\": \"dsn\" is not a radar station",
            ),
            (
                "optical,61100,utc,F51,0.2,0.3,,,,,\noptical,61101,utc,F51,0.2,,,,,,\n",
                "line 3, row 2, column \"sigma_dec_arcsec\"",
            ),
        ] {
            let e = refusal(&format!("{HEAD}{body}"));
            assert!(e.contains(needle), "{needle:?} not in {e}");
        }
    }

    #[test]
    fn the_header_is_checked_by_name() {
        for (text, needle) in [
            (
                "kind,epoch_mjd,scale,station,magic\n",
                "line 1, column \"magic\": unknown column",
            ),
            (
                "kind,epoch_mjd,station\n",
                "the required column \"scale\" is missing",
            ),
            (
                "kind,kind,scale,station,epoch_mjd\n",
                "column \"kind\": the column is given twice",
            ),
            ("kind,epoch_mjd,scale,station\n", "no row"),
        ] {
            let e = refusal(text);
            assert!(e.contains(needle), "{needle:?} not in {e}");
        }
    }
}
