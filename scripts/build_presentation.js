// Builds docs/final_presentation_draft.pptx from reports/tables/presentation_data.json.
//
//     uv run python scripts/presentation_data.py      (numbers and the app screenshot)
//     node scripts/build_presentation.js              (needs: npm install pptxgenjs)
//
// Five-minute flow asked for by the course: Problem, Data, Model, Live demo, Impact and limits.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.join(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(ROOT, "reports/tables/presentation_data.json"), "utf8"));
const OUT = path.join(ROOT, "docs/final_presentation_draft.pptx");

const THEME = {
  name: "Reservoir Foresight",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "12303A", lt1: "FFFFFF", dk2: "0F4C5C", lt2: "EAF3F4",
    accent1: "0F4C5C", accent2: "E36414", accent3: "5FA8B5", accent4: "9AA5A8", accent5: "2A7F62", accent6: "F2B134",
    hlink: "0F4C5C", folHlink: "5FA8B5",
  },
};
const H = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Istanbul Reservoir Foresight";
pres.author = "SIC AI capstone, Group 5";
const C = pres.SchemeColor;
const FOOT = "Istanbul Reservoir Foresight  |  Samsung Innovation Campus AI capstone, Group 5";

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.5, fontSize: 48, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 11.7, h: 1.6, fontSize: 22, color: C.background2, align: "left", valign: "top", margin: 0 }, text: "Subtitle" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: H.lt1 },
  margin: [0.6, 0.6, 0.8, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 1.25, fontSize: 30, bold: true, color: C.text2, align: "left", valign: "top", margin: 0 }, text: "Title" } },
    { text: { text: FOOT, options: { x: 0.6, y: 6.95, w: 9, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 12.1, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

const S = { problem: "Problem", data: "Data", model: "Model", demo: "Live demo", impact: "Impact and limits" };
const text = (slide, t, o) => slide.addText(t, { isTextBox: true, margin: 0, color: C.text1, fontSize: 16, valign: "top", ...o });
function card(slide, name, x, y, w, h) {
  slide.addShape(pres.ShapeType.roundRect, { objectName: name, x, y, w, h, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" } });
}
function stat(slide, name, x, y, w, big, label, color, size) {
  card(slide, name, x, y, w, 1.45);
  text(slide, big, { objectName: name + " value", x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.7, fontSize: size || 34, bold: true, color: color || C.text2, fontFace: "+mj-lt" });
  text(slide, label, { objectName: name + " label", x: x + 0.25, y: y + 0.88, w: w - 0.5, h: 0.5, fontSize: 14 });
}
const AXIS = { catAxisLabelColor: H.dk1, valAxisLabelColor: H.dk1, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: H.dk1,
  titleFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", valGridLine: { color: "D9E2E4", size: 0.75 }, catGridLine: { style: "none" } };

// 1. Title
pres.addSection({ title: S.problem });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: S.problem });
s.addText("Istanbul Reservoir Foresight", { placeholder: "title" });
s.addText([
  { text: "A 90-day early warning for the water stored in Istanbul's ten reservoirs", options: { breakLine: true } },
  { text: "Bora Çağılcı, Baran Öztürk, Hilal Asya Akbaş, Efe Taşdelen  |  SDG 6 and SDG 13", options: { fontSize: 16 } },
], { placeholder: "body" });
s.addNotes("We are Group 5. Our project forecasts how much water Istanbul's reservoirs will hold over the next 90 days, and how likely a shortage is. (15 seconds)");

// 2. Problem
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: S.problem });
s.addText("Full reservoirs cover about nine months of use, yet the public sees only today's level", { placeholder: "title" });
stat(s, "Capacity", 0.6, 1.85, 3.6, "868.7 million m³", "Total capacity of the ten reservoirs", null, 26);
stat(s, "Use", 0.6, 3.45, 3.6, "1.17 billion m³", "Used by the city in 2025, a record", null, 26);
stat(s, "Low", 0.6, 5.05, 3.6, `${D.low_2025[1]}%`, "Lowest level of 2025, on 7 December", C.accent2);
const every = D.monthly.labels.map((l, i) => (l.endsWith("-01") && (+l.slice(0, 4)) % 4 === 0 ? l.slice(0, 4) : ""));
s.addChart(pres.charts.LINE, [
  { name: "Monthly mean storage, % of capacity", labels: every, values: D.monthly.values },
  { name: "Warning threshold, 30%", labels: every, values: D.monthly.values.map(() => 30) },
], { objectName: "Storage since 2000", x: 4.5, y: 1.75, w: 8.2, h: 5.0, chartColors: [H.dk2, H.accent2], lineSize: 2, lineDataSymbol: "none",
  valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, catAxisLabelRotate: 0, catAxisTickLabelSkip: 1, showLegend: true, legendPos: "b",
  showTitle: true, title: "Total storage since 2000: below 30% in 2007-08, 2014, 2020-21, 2023, 2024 and 2025", titleFontSize: 13, titleColor: H.dk1, ...AXIS });
s.addNotes("Istanbul stores at most 869 million cubic metres but used 1.17 billion in 2025. Storage swings hard and fell below 30 percent again and again. İSKİ publishes one number a day, looking backward. Nobody can see the risk ahead. Problem sentence: for Istanbul's residents and planners, a shortage becomes visible only when it is close; we forecast storage 90 days ahead with daily storage and weather data and measure success by forecast error and by days of warning. (45 seconds)");

// 3. Data
pres.addSection({ title: S.data });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: S.data });
s.addText("The open daily record stopped in February 2024, so we rebuilt it source by source", { placeholder: "title" });
const src = [
  ["2000 to Feb 2024", "İBB Open Data: 8,520 daily values for each reservoir. We fixed a unit change and one corrupt day; 60 of 60 published figures reproduced."],
  ["Feb 2024 to today", "İSKİ's page (last 14 days only), archived copies, daily news articles, a site that republishes İSKİ's figure. Every value carries its source."],
  ["Weather", "ERA5 since 2000 and ECMWF forecasts from Open-Meteo, including the forecasts as they were issued each day since March 2024."],
];
src.forEach(([head, body], i) => {
  const y = 1.85 + i * 1.62;
  card(s, `Source ${i + 1}`, 0.6, y, 6.0, 1.45);
  text(s, head, { objectName: `Source ${i + 1} head`, x: 0.85, y: y + 0.12, w: 5.5, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
  text(s, body, { objectName: `Source ${i + 1} body`, x: 0.85, y: y + 0.48, w: 5.5, h: 0.92, fontSize: 14 });
});
const cov = D.coverage;
s.addChart(pres.charts.BAR, [
  { name: "Published value (İSKİ, news, republished)", labels: ["Days"], values: [cov.trusted] },
  { name: "Single newspaper reading, lower trust", labels: ["Days"], values: [cov.single] },
  { name: "Interpolated, gaps of 7 days or less", labels: ["Days"], values: [cov.interpolated] },
], { objectName: "Coverage after February 2024", x: 6.9, y: 1.75, w: 5.8, h: 3.6, barDir: "bar", barGrouping: "stacked", chartColors: [H.dk2, H.accent3, H.accent4],
  showValue: true, dataLabelPosition: "ctr", dataLabelColor: "FFFFFF", dataLabelFontSize: 14, dataLabelFontBold: true, showLegend: true, legendPos: "b",
  showTitle: true, title: `Where the ${cov.days.toLocaleString("en-US")} days since 20 Feb 2024 come from`, titleFontSize: 13, titleColor: H.dk1,
  valAxisHidden: true, catAxisHidden: true, ...AXIS, valGridLine: { style: "none" } });
text(s, "Only published values train and score the model. Lower-trust readings fill the picture, nothing more.",
  { objectName: "Data rule", x: 6.9, y: 5.55, w: 5.8, h: 0.9, fontSize: 16, italic: true, color: C.text2 });
s.addNotes("Data was the hardest part. The open İBB file ends in February 2024 and our request for more was not answered. İSKİ's own page shows only the last 14 days. So we combined İSKİ captures, archived copies, daily news articles and a republishing site, and checked each against İSKİ on shared days. Weaker newspaper readings are kept apart and never used for training or scoring. (45 seconds)");

// 4. Model
pres.addSection({ title: S.model });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: S.model });
s.addText("One model of the daily change, rolled forward 500 times with different weather", { placeholder: "title" });
const steps = [
  ["1", "Possible weather", "ECMWF ensemble for two weeks, extended range to day 45, then the weather of each past year"],
  ["2", "Daily change", "LightGBM turns the rain, evaporation, level and season of each day into a change in storage"],
  ["3", "Roll forward", "Add the change day by day for 90 days, never below 0% or above 100%"],
  ["4", "Read the spread", "Median path, 80% band and the share of paths that fall below 30%"],
];
steps.forEach(([n, head, body], i) => {
  const x = 0.6 + i * 3.08;
  card(s, `Step ${n}`, x, 1.9, 2.85, 2.75);
  s.addShape(pres.ShapeType.ellipse, { objectName: `Step ${n} badge`, x: x + 0.25, y: 2.1, w: 0.55, h: 0.55, fill: { color: C.text2 }, line: { type: "none" } });
  text(s, n, { objectName: `Step ${n} number`, x: x + 0.25, y: 2.1, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
  text(s, head, { objectName: `Step ${n} head`, x: x + 0.25, y: 2.8, w: 2.4, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  text(s, body, { objectName: `Step ${n} body`, x: x + 0.25, y: 3.22, w: 2.4, h: 1.35, fontSize: 14 });
});
text(s, "Checked without hindsight", { objectName: "Evaluation head", x: 0.6, y: 4.95, w: 4, h: 0.4, fontSize: 18, bold: true, color: C.accent2 });
text(s, [
  { text: "Trained on 2000 to 2021, tuned on 2022 to 2023, tested on 2024 to 2026.", options: { bullet: true, breakLine: true } },
  { text: "Each test forecast uses only the weather forecast that had been issued on that day.", options: { bullet: true, breakLine: true } },
  { text: "Compared with four simpler methods: no change, the usual seasonal course, SARIMAX, and what past years did.", options: { bullet: true } },
], { objectName: "Evaluation points", x: 0.6, y: 5.38, w: 12.1, h: 1.35, fontSize: 15, paraSpaceAfter: 4 });
s.addNotes("Storage itself is easy to predict tomorrow and hard in three months. So the model learns the daily change, mostly inflow from rain, and we roll it forward 90 days. We do that 500 times with different possible weather; the spread is the uncertainty. The evaluation is strict: test forecasts only use what was known on the day. (45 seconds)");

// 5. Results
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: S.model });
s.addText("More accurate than every simple method, most clearly in the first month", { placeholder: "title" });
const order = ["LightGBM roll-out", "SARIMAX, calendar only", "Day-of-year climatology", "Historical-change ensemble", "Persistence"];
const label = { "LightGBM roll-out": "Our model", "SARIMAX, calendar only": "SARIMAX", "Day-of-year climatology": "Seasonal course", "Historical-change ensemble": "Past years' changes", "Persistence": "No change" };
s.addChart(pres.charts.BAR, order.map((m) => ({ name: label[m], labels: ["30 days", "60 days", "90 days"], values: [30, 60, 90].map((h) => D.mae[m][h]) })),
  { objectName: "Error by horizon", x: 0.6, y: 1.75, w: 7.6, h: 5.0, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [H.dk2, H.accent3, H.accent5, H.accent6, H.accent4], showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: H.dk1,
    dataLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true,
    title: `Mean error of the forecast, percentage points (${D.n_forecasts} test forecasts, 2024 to 2026)`, titleFontSize: 13, titleColor: H.dk1, valAxisMinVal: 0, ...AXIS });
const lead = (d, m) => D.lead[`${d}|${m}`];
stat(s, "Lead 2024", 8.5, 1.85, 4.2, `${lead("2024-11-08", "LightGBM roll-out")} days`, "of warning before the fall below 30% on 8 Nov 2024", C.accent2);
stat(s, "Lead 2025", 8.5, 3.45, 4.2, `${lead("2025-09-27", "LightGBM roll-out")} days`, "of warning before the fall on 27 Sep 2025", C.accent2);
text(s, [
  { text: `Said openly: a simple method based on past years warned as early (${lead("2024-11-08", "Historical-change ensemble")} and ${lead("2025-09-27", "Historical-change ensemble")} days). `, options: {} },
  { text: `Our warning caught ${Math.round(D.recall90 * 100)}% of the risky days, and only four falls exist to test on.`, options: {} },
], { objectName: "Honest note", x: 8.5, y: 5.1, w: 4.2, h: 1.65, fontSize: 14 });
s.addNotes(`After 30 days our median forecast is off by ${D.mae["LightGBM roll-out"][30]} points; the best simple method by ${D.mae["SARIMAX, calendar only"][30]}. At 90 days the gap is small, because nobody can forecast rain that far. The warning was on for three weeks before the 2024 fall and five weeks before the 2025 fall. We also say what did not work: a simple method warned about as early. (45 seconds, then switch to the live app)`);

// 6. Live demo
pres.addSection({ title: S.demo });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: S.demo });
s.addText("Live demo: today's outlook, a saving scenario, and a forecast replayed", { placeholder: "title" });
s.addImage({ objectName: "App screenshot", path: path.join(ROOT, "reports/figures/app_today.png"), x: 0.6, y: 1.8, w: 7.6, h: 4.81,
  altText: "Screenshot of the Today page of the app: current level, 90-day fan chart and chance of falling below 30%" });
const demo = [
  ["Today", `Level ${D.last[1]}% on ${D.last[0]}; median path, 80% band and the chance of falling below 30%.`],
  ["Scenario", "Move consumption to -20%: about 10 more days of stored water after 90 days."],
  ["Replay", "Pick 30 July 2025: the forecast made that day gave a 21% chance of a fall within 90 days. It happened on 27 September."],
];
demo.forEach(([head, body], i) => {
  const y = 1.85 + i * 1.62;
  card(s, `Demo ${head}`, 8.5, y, 4.2, 1.45);
  text(s, head, { objectName: `Demo ${head} head`, x: 8.75, y: y + 0.12, w: 3.7, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
  text(s, body, { objectName: `Demo ${head} body`, x: 8.75, y: y + 0.48, w: 3.7, h: 0.92, fontSize: 14 });
});
s.addNotes("Open the app before the talk (istanbul-reservoir-foresight.streamlit.app); the free host needs a minute to wake up. Show Today, then the Scenario slider at minus 20 percent, then Replay for 30 July 2025. This slide is the backup if the connection fails. (75 seconds)");

// 7. Impact and limits
pres.addSection({ title: S.impact });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: S.impact });
s.addText("Three to five weeks of notice, with limits we state openly", { placeholder: "title" });
card(s, "Impact", 0.6, 1.85, 5.9, 4.85);
card(s, "Limits", 6.8, 1.85, 5.9, 4.85);
text(s, "Who gains what", { objectName: "Impact head", x: 0.9, y: 2.05, w: 5.3, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
text(s, [
  { text: "Residents and the people who plan saving campaigns see the risk ahead, not only today's level.", options: { bullet: true, breakLine: true } },
  { text: "A 20% saving shows up as about 10 extra days of water after three months.", options: { bullet: true, breakLine: true } },
  { text: "Open code, open data and a daily update: other cities with reservoirs can reuse it.", options: { bullet: true, breakLine: true } },
  { text: "Next: a daily series from İSKİ, real archived ensemble forecasts (we save them every day now), consumption as a model input.", options: { bullet: true } },
], { objectName: "Impact points", x: 0.9, y: 2.65, w: 5.3, h: 3.9, fontSize: 17, paraSpaceAfter: 12 });
text(s, "Limits", { objectName: "Limits head", x: 7.1, y: 2.05, w: 5.3, h: 0.45, fontSize: 20, bold: true, color: C.accent2 });
text(s, [
  { text: "A student project, not an official İSKİ or İBB forecast.", options: { bullet: true, breakLine: true } },
  { text: "Rain beyond two weeks cannot be forecast; the band is wide for that reason.", options: { bullet: true, breakLine: true } },
  { text: "Only four falls below 30% to test the warning on.", options: { bullet: true, breakLine: true } },
  { text: "The model does not see consumption or transfers; scenario effects are a water-balance assumption.", options: { bullet: true, breakLine: true } },
  { text: `Since February 2024, ${cov.trusted} of ${cov.days.toLocaleString("en-US")} days are published values.`, options: { bullet: true } },
], { objectName: "Limits points", x: 7.1, y: 2.65, w: 5.3, h: 3.9, fontSize: 17, paraSpaceAfter: 12 });
s.addNotes("Impact in one number: three to five weeks of notice before the last two falls below 30 percent, and a saving scenario anyone can try. The limits are on the slide and in the app. Thank you. (40 seconds)");

(async () => {
  await pres.writeFile({ fileName: OUT });
  const applyTheme = process.env.PPTX_SKILL && require(path.join(process.env.PPTX_SKILL, "scripts/apply_theme.js")).applyTheme;
  if (applyTheme) await applyTheme(OUT, THEME);
  else console.log("note: theme colors not applied (set PPTX_SKILL to the pptx skill folder)");
  console.log("saved", path.relative(ROOT, OUT));
})();
