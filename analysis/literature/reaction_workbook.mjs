// Format the offline reaction inventory using the external Artifact Tool runtime.
import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [input, outputDir, outputFile = "da-reaction-table.xlsx"] = process.argv.slice(2);
if (!input || !outputDir) throw new Error("Usage: reaction_workbook.mjs INPUT_JSON OUTPUT_DIR");
const payload = JSON.parse(await fs.readFile(input, "utf8"));
const workbook = Workbook.create();
await fs.mkdir(outputDir, { recursive: true });

const numericColumns = new Set([
  "observation_count", "paper_count", "activation_value", "reaction_energy_value",
  "reverse_activation_value",
  "temperature_value", "k2_value", "k2_error",
  "ts_electronic_energy_hartree", "ts_imaginary_frequency_count",
  "electronic_energy_hartree", "reported_imaginary_frequency_count",
  "page_start", "page_end", "source_block", "atom_count",
  "source_section", "zpve_hartree", "scan_rate_C_min", "cooling_gel_temperature_C",
  "heating_gel_temperature_C", "equilibrium_gel_temperature_C", "maleimide_to_furan_ratio",
  "functionality_diene", "functionality_ene", "theoretical_gel_conversion",
  "theoretical_gel_temperature_C",
  "k_forward_reported", "k_reverse_reported", "kinetic_order", "apparent_rate_value",
  "fit_r2", "activation_energy_kJ_mol", "preexponential_value",
  "reactant_source_page", "product_source_page",
  "incorporated_water_equivalents",
  "source_TS_number", "imaginary_frequency_magnitude", "source_S_Angstrom",
  "geometry_S_Angstrom", "Eact1", "Eact2",
  "free_energy_hartree", "lowest_frequency_cm_1", "zpve_kcal_mol",
]);

function columnName(index) {
  let result = "";
  for (let n = index + 1; n; n = Math.floor((n - 1) / 26)) {
    result = String.fromCharCode(65 + (n - 1) % 26) + result;
  }
  return result;
}

const checks = [];
for (const spec of payload.sheets) {
  const sheet = workbook.worksheets.add(spec.name);
  sheet.showGridLines = false;
  if (spec.name === "Reactions") sheet.tabColor = "#243E63";
  if (spec.name === "Pending") sheet.tabColor = "#B78A3C";
  const lastColumn = columnName(spec.columns.length - 1);
  const lastRow = spec.rows.length + 1;
  const headers = spec.columns.map(c => c.replaceAll("_", " "));
  sheet.getRange(`A1:${lastColumn}1`).values = [headers];
  const values = spec.rows.map(row => spec.columns.map(column => {
    const value = row[column];
    if (value === null || value === undefined) return null;
    if (Array.isArray(value)) return value.join("\n");
    if (typeof value === "string" && value.startsWith("=")) return "'" + value;
    return value;
  }));
  for (let start = 0; start < values.length; start += 2000) {
    const chunk = values.slice(start, start + 2000);
    sheet.getRangeByIndexes(start + 1, 0, chunk.length, spec.columns.length).values = chunk;
  }
  const all = sheet.getRange(`A1:${lastColumn}${lastRow}`);
  all.format.font = { name: "Arial", size: 10, color: "#202B3B" };
  all.format.verticalAlignment = "top";
  all.format.wrapText = true;
  all.format.rowHeight = 70;
  const widths = spec.columns.map((column, index) => {
    if (spec.name === "Definitions") return index === 0 ? 28 : 120;
    if (column === "sources") return 54;
    if (column.endsWith("smiles")) return 42;
    if (column === "notes") return 72;
    if (column === "source_locator") return 52;
    if (column === "method" || column === "energy_reference") return 45;
    if (numericColumns.has(column)) return 21;
    return 33;
  });
  spec.columns.forEach((column, index) => {
    const range = sheet.getRange(`${columnName(index)}1:${columnName(index)}${lastRow}`);
    range.format.columnWidth = widths[index];
    if (numericColumns.has(column)) {
      sheet.getRange(`${columnName(index)}2:${columnName(index)}${lastRow}`)
        .setNumberFormat(spec.numberFormats?.[column] ?? (column.endsWith("count") || ["page_start", "page_end", "source_block", "source_section", "functionality_diene", "functionality_ene", "kinetic_order", "reactant_source_page", "product_source_page", "incorporated_water_equivalents"].includes(column) ? "#,##0" :
          column.startsWith("k2_") || ["k_forward_reported", "k_reverse_reported", "apparent_rate_value", "preexponential_value"].includes(column) ? "0.000E+00" :
            column.endsWith("electronic_energy_hartree") || column === "zpve_hartree" ? "0.00000000" :
              column.includes("gel_temperature_C") || column === "scan_rate_C_min" || column === "maleimide_to_furan_ratio" ? "0.0" : "0.000000"));
      range.format.horizontalAlignment = "right";
    }
  });
  // Fit long, unbroken SMILES as well as wrapped DOI lists. Bound by Excel's row limit.
  const heights = values.map(row => {
    const lines = row.map((value, index) => {
      const capacity = Math.max(10, Math.floor(widths[index] * 0.95));
      return String(value ?? "").split("\n")
        .reduce((n, line) => n + Math.max(1, Math.ceil(line.length / capacity)), 0);
    });
    return Math.min(409, Math.max(32, Math.max(...lines) * 14 + 10));
  });
  for (let start = 0; start < heights.length;) {
    let end = start + 1;
    while (end < heights.length && heights[end] === heights[start]) end++;
    sheet.getRange(`A${start + 2}:${lastColumn}${end + 1}`).format.rowHeight = heights[start];
    start = end;
  }
  const table = sheet.tables.add(`A1:${lastColumn}${lastRow}`, true, `${spec.name}Table`);
  table.showFilterButton = true;
  const header = sheet.getRange(`A1:${lastColumn}1`);
  header.format = {
    fill: "#243E63",
    font: { name: "Arial", size: 10, color: "#FFFFFF", bold: true },
    rowHeight: 32, wrapText: true,
    verticalAlignment: "center", horizontalAlignment: "center",
  };
  sheet.freezePanes.freezeRows(1);
  checks.push({sheet: spec.name, dataRows: values.length, columns: spec.columns.length});
  console.log(JSON.stringify(checks.at(-1)));
}

workbook.recalculate();
for (const spec of payload.sheets) {
  const last = spec.name === "Definitions" ? "B" : "D";
  const region = `A1:${last}${spec.name === "Definitions" ? 5 : 4}`;
  const preview = await workbook.render({sheetName: spec.name, range: region, scale: 1.5});
  await fs.writeFile(path.join(outputDir, `${spec.name}-preview.png`),
    new Uint8Array(await preview.arrayBuffer()));
  if (spec.name === "Experimental" || spec.name === "KineticsPending") {
    const measurementPreview = await workbook.render({
      sheetName: spec.name,
      range: spec.name === "Experimental" ? "I1:P4" : "E1:J4",
      scale: 1.5,
    });
    await fs.writeFile(path.join(outputDir, `${spec.name}-measurements-preview.png`),
      new Uint8Array(await measurementPreview.arrayBuffer()));
  }
  for (const region of spec.previewRanges ?? []) {
    const detail = await workbook.render({
      sheetName: spec.name, range: region.range, scale: 1.5,
    });
    await fs.writeFile(path.join(outputDir, `${spec.name}-${region.label}-preview.png`),
      new Uint8Array(await detail.arrayBuffer()));
  }
  const inspected = await workbook.inspect({
    kind: "table", range: `${spec.name}!A1:${last}3`,
    include: "values", tableMaxRows: 3, tableMaxCols: 4, maxChars: 1300,
  });
  console.log(inspected.ndjson);
}
const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save(path.join(outputDir, outputFile));
await fs.writeFile(path.join(outputDir, "workbook-validation.json"),
  JSON.stringify({sheets: checks, formulas: 0, valuesOnly: true}, null, 2));
console.log("Workbook exported.");
