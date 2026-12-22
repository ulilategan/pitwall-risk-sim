"""
build_workbook.py
=================
Builds excel/pitwall_cost_staffing.xlsx: the threshold, cost and staffing
results as live Excel formulas, so anyone can change the inputs without Python.

Sheets
------
Inputs and results   change the yellow cells; everything else recalculates
Cost curve           cost, false alarms and team size at different thresholds
Staffing             Erlang C for 1 to 10 analysts
Cost scenarios       saving vs fixed rules when missed-case costs change
Player scores        model scores and rule flags the formulas count from

Run model.py first. Usage:  python src/build_workbook.py
Open the file in Excel and save it once, so the results are stored in it.
"""
import re
import sqlite3
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.text import RichText
from openpyxl.drawing.text import CharacterProperties, Font as ChartFont, Paragraph, ParagraphProperties
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.properties import PageSetupProperties

from decision import ANALYST_HOURLY, COSTS, FRICTION, LAUNCH_K, REVIEW_HOURS, fixed_rules
from queue_sim import DAYS, HOURS_PER_DAY, SLA_HOURS, SLA_TARGET

DB = Path("data/pitwall.db")
FILE = Path("excel/pitwall_cost_staffing.xlsx")

# Raleway for words. Its digits sit unevenly on the line, so numbers use Arial.
TEXT, NUM, SIZE = "Raleway", "Arial", 10
HEAD = PatternFill("solid", fgColor="112236")
INPUT = PatternFill("solid", fgColor="FFFF00")
RAND, PCT, INT, PROB = '"R"#,##0', "0.0%", "#,##0", "0.000"
MAIN = "'Inputs and results'!"
# Names for the input cells, so formulas can be read: =review_hours*hourly
NAMES = ["cost_fraud", "cost_harm", "hourly", "review_hours", "friction", "hours_day",
         "days", "sla_hours", "sla_target", "multiple"]


def header(ws, row, values, col=1):
    for i, v in enumerate(values):
        c = ws.cell(row, col + i, v)
        c.font = Font(name=TEXT, size=SIZE, bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")


def level_digits(text, **style):
    """Text with any numbers inside it set in the number font."""
    parts = [p for p in re.split(r"(\d[\d,.]*\d%?|\d%?)", text) if p]
    if len(parts) == 1:
        return text
    return CellRichText(*(TextBlock(InlineFont(rFont=NUM if p[0].isdigit() else TEXT, sz=SIZE, **style), p)
                          for p in parts))


def title(ws, text, note):
    ws["A1"] = text
    ws["A1"].font = Font(name=TEXT, size=14, bold=True)
    ws["A2"] = level_digits(note, i=True, color="666666")
    ws["A2"].font = Font(name=TEXT, size=SIZE, italic=True, color="666666")


def counts(tf, th, n):
    """Formulas for (fraud caught, harm caught, fraud false, harm false, flagged, normal flagged)."""
    pf, ph, yf, yh = (f"'Player scores'!${c}$2:${c}${n}" for c in "BCDE")
    f, h = f'">"&{tf}', f'">"&{th}'
    return [f"COUNTIFS({pf},{f},{yf},1)", f"COUNTIFS({ph},{h},{yh},1)",
            f"COUNTIFS({pf},{f},{yf},0)", f"COUNTIFS({ph},{h},{yh},0)",
            f"(COUNTIFS({pf},{f})+COUNTIFS({ph},{h})-COUNTIFS({pf},{f},{ph},{h}))",
            f"(COUNTIFS({pf},{f},{yf},0,{yh},0)+COUNTIFS({ph},{h},{yf},0,{yh},0)"
            f"-COUNTIFS({pf},{f},{ph},{h},{yf},0,{yh},0))"]


def within_sla(c, lam):
    """Erlang C share picked up in time, written with Excel's Poisson function."""
    a = f"({lam}*review_hours)"
    b = f"(POISSON({c},{a},FALSE)/POISSON({c},{a},TRUE))"      # Erlang B
    rho = f"({a}/{c})"
    return (f"=IF({rho}>=1,0,1-{b}/(1-{rho}*(1-{b}))"
            f"*EXP(-({c}/review_hours-{lam})*sla_hours))")


def main():
    with sqlite3.connect(DB) as con:
        df = pd.read_sql("""SELECT f.*, r.p_fraud, r.p_harm, l.is_fraud, l.is_at_risk
                            FROM player_features f JOIN risk_scores r USING (player_id)
                            JOIN labels l USING (player_id) ORDER BY player_id""", con)
    rule_f, rule_h = fixed_rules(df)
    n = len(df) + 1
    wb = Workbook()
    ws = wb.active
    ws.title = "Inputs and results"
    curve, staff, scen, data = (wb.create_sheet(s) for s in
                                ("Cost curve", "Staffing", "Cost scenarios", "Player scores"))

    # ------------------------------------------------------------ player data
    header(data, 1, ["player_id", "p_fraud", "p_harm", "is_fraud", "is_at_risk", "rule_fraud", "rule_harm"])
    for row in zip(df.player_id, df.p_fraud, df.p_harm, df.is_fraud, df.is_at_risk,
                   rule_f.astype(int), rule_h.astype(int)):
        data.append([float(v) if isinstance(v, float) else int(v) for v in row])

    # ---------------------------------------------------------------- inputs
    title(ws, "Pit Wall: cost and staffing workbook",
          "Synthetic data, 10,000 players over 90 days. Change the yellow cells; everything else is a formula.")
    header(ws, 4, ["Input", "Value", "Note"])
    inputs = [
        ("Cost of a missed fraud case (R)", COSTS["fraud"]["C_FN"], "Illustrative estimate", RAND),
        ("Cost of a missed harm case (R)", COSTS["harm"]["C_FN"], "Illustrative estimate", RAND),
        ("Analyst cost per hour (R)", ANALYST_HOURLY, "Illustrative, on the high side (docs/SOURCES.md, row 12)", RAND),
        ("Review time per alert (hours)", REVIEW_HOURS, "Illustrative: 45 minutes", "0.00"),
        ("Customer friction per false alarm (R)", FRICTION, "Illustrative estimate", RAND),
        ("Working hours per day", HOURS_PER_DAY, "One shift", INT),
        ("Days in the period", DAYS, "Length of the simulated data. Keep at 90", INT),
        ("Pickup target (working hours)", SLA_HOURS, "Illustrative service level", INT),
        ("Share of alerts to pick up in time", SLA_TARGET, "Illustrative service level", "0%"),
        ("Threshold as a multiple of p*", LAUNCH_K, "2 is the suggested launch setting. 1 is p* itself", "0.0"),
    ]
    for i, (label, value, note, fmt) in enumerate(inputs):
        r = 5 + i
        ws.cell(r, 1, label)
        c = ws.cell(r, 2, value)
        c.fill, c.font, c.number_format = INPUT, Font(name=NUM, size=SIZE, color="0000FF"), fmt
        ws.cell(r, 3, level_digits(note))
        wb.defined_names[NAMES[i]] = DefinedName(NAMES[i], attr_text=f"{MAIN}$B${r}")

    header(ws, 19, ["Threshold", "Fraud", "Harm"])
    ws.append(["Cost of a false alarm (R)", "=hourly*review_hours+friction", "=hourly*review_hours+friction"])
    ws.append(["p* = false alarm / (false alarm + missed case)", "=B20/(B20+cost_fraud)", "=C20/(C20+cost_harm)"])
    ws.append(["Chosen threshold (p* x multiple)", "=B21*multiple", "=C21*multiple"])
    for r, fmt in ((20, RAND), (21, PROB), (22, PROB)):
        for c in "BC":
            ws[f"{c}{r}"].number_format = fmt
    wb.defined_names["false_alarm"] = DefinedName("false_alarm", attr_text=f"{MAIN}$B$20")

    # --------------------------------------------------------------- results
    header(ws, 24, ["Result", "Fixed rules", "Model at p*", "Model at chosen multiple"])
    yf, yh, rf, rh = (f"'Player scores'!${c}$2:${c}${n}" for c in "DEFG")
    rules = [f"COUNTIFS({rf},1,{yf},1)", f"COUNTIFS({rh},1,{yh},1)", f"COUNTIFS({rf},1,{yf},0)",
             f"COUNTIFS({rh},1,{yh},0)", f"(SUM({rf})+SUM({rh})-COUNTIFS({rf},1,{rh},1))",
             f"(COUNTIFS({rf},1,{yf},0,{yh},0)+COUNTIFS({rh},1,{yf},0,{yh},0)"
             f"-COUNTIFS({rf},1,{rh},1,{yf},0,{yh},0))"]
    labels = ["Fraud caught", "Harm caught", "Fraud cases missed", "Harm cases missed",
              "False alarms (fraud + harm)", "Players flagged", "Normal players flagged",
              "Alerts per working hour", "Expected cost (R)", "Saving vs fixed rules (R)",
              "Analysts needed for the target", "Cost of that team for the period (R)"]
    for i, label in enumerate(labels):
        ws.cell(25 + i, 1, label)
    for col, k, staff_col in (("B", rules, "B"), ("C", counts("$B$21", "$C$21", n), "C"),
                              ("D", counts("$B$22", "$C$22", n), "D")):
        cells = [f"={k[0]}/SUM({yf})", f"={k[1]}/SUM({yh})", f"=SUM({yf})-{k[0]}", f"=SUM({yh})-{k[1]}",
                 f"={k[2]}+{k[3]}", f"={k[4]}", f"={k[5]}/COUNTIFS({yf},0,{yh},0)",
                 f"={col}30/(days*hours_day)",
                 f"={col}29*false_alarm+{col}27*cost_fraud+{col}28*cost_harm", f"=$B$33-{col}33",
                 f'=IF(COUNTIF(Staffing!{staff_col}5:{staff_col}14,">="&sla_target)=0,"over 10",'
                 f'11-COUNTIF(Staffing!{staff_col}5:{staff_col}14,">="&sla_target))',
                 f'=IF(ISNUMBER({col}35),{col}35*hourly*hours_day*days,"n/a")']
        for i, (f, fmt) in enumerate(zip(cells, [PCT, PCT, INT, INT, INT, INT, PCT, "0.0", RAND, RAND, INT, RAND])):
            ws[f"{col}{25 + i}"] = f
            ws[f"{col}{25 + i}"].number_format = fmt
    ws["A38"] = ("Expected cost prices review time per false alarm, so it already includes some analyst time. "
                 "Do not add the team cost to it.")

    # ------------------------------------------------------------ cost curve
    title(curve, "What happens as the threshold moves", "Both thresholds are the same multiple of p*. Below 1 alerts more, above 1 alerts less.")
    header(curve, 4, ["Multiple of p*", "Fraud threshold", "Harm threshold", "Fraud caught", "Harm caught",
                      "False alarms", "Players flagged", "Expected cost (R)", "Fixed rules cost (R)"])
    for i, m in enumerate([0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 7.5, 10]):
        r = 5 + i
        k = counts(f"$B{r}", f"$C{r}", n)
        row = [m, f"=$A{r}*{MAIN}$B$21", f"=$A{r}*{MAIN}$C$21", f"={k[0]}/SUM({yf})", f"={k[1]}/SUM({yh})",
               f"={k[2]}+{k[3]}", f"={k[4]}",
               f"=F{r}*false_alarm+(1-D{r})*SUM({yf})*cost_fraud+(1-E{r})*SUM({yh})*cost_harm", f"={MAIN}$B$33"]
        for j, (v, fmt) in enumerate(zip(row, ["0.00", PROB, PROB, PCT, PCT, INT, INT, RAND, RAND])):
            curve.cell(r, j + 1, v).number_format = fmt
    add_chart(curve, "Expected cost by threshold", "Multiple of p*", "Rand per period", (8, 9), 4, 18, "K4", RAND)

    # -------------------------------------------------------------- staffing
    title(staff, "Share of alerts picked up in time, by team size", "Erlang C queue. 0% means the queue grows without limit.")
    header(staff, 4, ["Analysts", "Fixed rules", "Model at p*", "Model at chosen multiple", "Target"])
    for c in range(1, 11):
        r = 4 + c
        staff.cell(r, 1, c)
        for col in "BCD":
            staff[f"{col}{r}"] = within_sla(f"$A{r}", f"{MAIN}{col}$32")
        staff[f"E{r}"] = "=sla_target"
        for col in "BCDE":
            staff[f"{col}{r}"].number_format = PCT
    add_chart(staff, "Picked up within the target time", "Analysts on shift", "Share of alerts", (2, 5), 4, 14, "G4", "0%")

    # -------------------------------------------------------- cost scenarios
    title(scen, "Saving vs fixed rules when missed-case costs change",
          "Each row recalculates p*, applies the chosen multiple and compares it with the rules.")
    header(scen, 4, ["Missed fraud (R)", "Missed harm (R)", "Fraud threshold", "Harm threshold",
                     "Model cost (R)", "Fixed rules cost (R)", "Saving (R)", "False alarms: model", "False alarms: rules"])
    r = 5
    for cf in (10_000, 20_000, 30_000, 40_000):
        for ch in (7_500, 15_000, 30_000):
            k = counts(f"$C{r}", f"$D{r}", n)
            row = [cf, ch, f"=multiple*false_alarm/(false_alarm+A{r})", f"=multiple*false_alarm/(false_alarm+B{r})",
                   f"=H{r}*false_alarm+(SUM({yf})-{k[0]})*A{r}+(SUM({yh})-{k[1]})*B{r}",
                   f"=I{r}*false_alarm+{MAIN}$B$27*A{r}+{MAIN}$B$28*B{r}", f"=F{r}-E{r}",
                   f"={k[2]}+{k[3]}", f"={MAIN}$B$29"]
            for j, (v, fmt) in enumerate(zip(row, [RAND, RAND, PROB, PROB, RAND, RAND, RAND, INT, INT])):
                scen.cell(r, j + 1, v).number_format = fmt
            for col in "AB":
                scen[f"{col}{r}"].fill = INPUT
                scen[f"{col}{r}"].font = Font(name=NUM, size=SIZE, color="0000FF")
            r += 1

    # ------------------------------------------------------------- finishing
    text_font, num_font = Font(name=TEXT, size=SIZE), Font(name=NUM, size=SIZE)
    for sheet in wb:
        for row in sheet.iter_rows():
            for c in row:
                if c.font.name not in (TEXT, NUM):      # not styled above
                    c.font = text_font if c.data_type == "s" else num_font
        for i in range(1, sheet.max_column + 1):
            sheet.column_dimensions[get_column_letter(i)].width = 17
        sheet.sheet_view.showGridLines = False
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToHeight = 0
        sheet.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ws.column_dimensions["A"].width = 46
    ws.column_dimensions["D"].width = 24
    data.freeze_panes = "A2"
    wb.properties.creator = "Pit Wall"
    FILE.parent.mkdir(exist_ok=True)
    wb.save(FILE)
    print(f"Saved {FILE}")


def chart_font(name, size):
    return CharacterProperties(latin=ChartFont(typeface=name), sz=size)


def chart_text(name):
    style = ParagraphProperties(defRPr=chart_font(name, 1000))
    return RichText(p=[Paragraph(pPr=style, endParaRPr=CharacterProperties())])


def add_chart(ws, name, x, y, cols, head, last, anchor, fmt):
    ch = LineChart()
    ch.title, ch.x_axis.title, ch.y_axis.title = name, x, y
    ch.add_data(Reference(ws, min_col=cols[0], max_col=cols[1], min_row=head, max_row=last), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=head + 1, max_row=last))
    ch.height, ch.width = 9, 17
    ch.roundedCorners = False
    ch.legend.position, ch.legend.overlay = "b", False
    ch.title.overlay = ch.x_axis.title.overlay = ch.y_axis.title.overlay = False
    ch.x_axis.delete = ch.y_axis.delete = False
    ch.y_axis.number_format = fmt
    ch.y_axis.scaling.min = 0
    ch.legend.txPr = chart_text(TEXT)
    ch.x_axis.txPr = ch.y_axis.txPr = chart_text(NUM)
    for t, size in ((ch.title, 1400), (ch.x_axis.title, 1000), (ch.y_axis.title, 1000)):
        for p in t.tx.rich.p:
            p.pPr = ParagraphProperties(defRPr=chart_font(TEXT, size))
            for run in p.r:
                run.rPr = chart_font(TEXT, size)
    for s in ch.series:
        s.smooth = False
    ws.add_chart(ch, anchor)


if __name__ == "__main__":
    main()
