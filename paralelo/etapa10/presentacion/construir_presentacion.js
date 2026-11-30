// Presentación final (15 min). Cifras de ../cifras_finales.md, figuras de informe/figuras.
// Uso: node construir_presentacion.js <raiz_repo> <salida.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const ROOT = process.argv[2];
const OUT = process.argv[3];
const FIG = path.join(ROOT, "informe", "figuras");

const THEME = {
  name: "Litofacies",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C2733", lt1: "FFFFFF", dk2: "3E4C59", lt2: "EEF1F4",
    accent1: "C27C2C", accent2: "3B6E8F", accent3: "257DE0", accent4: "F47230",
    accent5: "8A97A3", accent6: "5E8C61", hlink: "3B6E8F", folHlink: "3B6E8F",
  },
};
const HEX = THEME.colors;

const notes = {};
const md = fs.readFileSync(path.join(__dirname, "notas_orador.md"), "utf8");
for (const block of md.split(/^## /m).slice(1)) {
  const [head, ...rest] = block.split("\n");
  const n = parseInt(head, 10);
  notes[n] = { speaker: head.split("·")[1].trim(), text: rest.join("\n").trim() };
}

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Predicción automática de litofacies";
pres.author = "Equipo 7";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "OSCURA",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.2, w: 5.6, h: 2.0, fontSize: 30, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.35, w: 5.6, h: 1.6, fontSize: 14,
      color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENIDO",
  background: { color: C.background1 },
  margin: [0.4, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.95, fontSize: 22, bold: true,
      color: C.text1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.1, y: 5.22, w: 0.4, h: 0.25, fontSize: 10, color: C.accent5, align: "right" },
});

function footer(slide, n, punto) {
  slide.addText(`${notes[n].speaker}  ·  ${punto}`, {
    x: 0.5, y: 5.22, w: 6.5, h: 0.25, fontSize: 10, color: C.accent5, margin: 0, isTextBox: true, objectName: "pie",
  });
}

function content(n, title, punto) {
  const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: punto });
  s.addText(title, { placeholder: "title" });
  footer(s, n, punto);
  s.addNotes(notes[n].text);
  return s;
}

function stat(slide, x, y, w, value, label, color, name, h = 1.25) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: C.background2 }, objectName: name + "_fondo" });
  slide.addText(value, { x: x + 0.15, y: y + 0.08, w: w - 0.3, h: 0.62, fontSize: 30, bold: true, color,
    fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: name + "_valor" });
  slide.addText(label, { x: x + 0.15, y: y + 0.7, w: w - 0.3, h: 0.5, fontSize: 12, color: C.text2, margin: 0,
    valign: "top", isTextBox: true, objectName: name + "_rotulo" });
}

function para(slide, items, x, y, w, h, size = 14) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, paraSpaceAfter: 8,
    breakLine: i < items.length - 1 } }));
  slide.addText(runs, { x, y, w, h, fontSize: size, color: C.text1, valign: "top", margin: 0, isTextBox: true,
    objectName: "texto" });
}

// columna de capas usada como motivo en las diapositivas oscuras
function strata(slide, x, y, w, h) {
  const layers = [[0.10, "8A97A3"], [0.06, "C27C2C"], [0.16, "5B6B78"], [0.05, "D9A75E"], [0.12, "8A97A3"],
    [0.08, "C27C2C"], [0.18, "4A5866"], [0.07, "D9A75E"], [0.18, "6F7E8B"]];
  let yy = y;
  layers.forEach(([f, col], i) => {
    slide.addShape(pres.shapes.RECTANGLE, { x, y: yy, w, h: h * f, fill: { color: col }, line: { color: HEX.dk1, width: 1.5 },
      objectName: `capa_${i}` });
    yy += h * f;
  });
  slide.addShape(pres.shapes.RECTANGLE, { x: x + w / 2 - 0.06, y: y - 0.25, w: 0.12, h: h + 0.25,
    fill: { color: HEX.lt1 }, line: { color: HEX.lt1 }, objectName: "pozo" });
}

// 1. Portada
pres.addSection({ title: "Nombre e integrantes" });
{
  const s = pres.addSlide({ masterName: "OSCURA", sectionTitle: "Nombre e integrantes" });
  s.addText("¿Puede un modelo leer la roca de un pozo que nunca vio?", { placeholder: "title" });
  s.addText([
    { text: "Predicción automática de litofacies con registros de pozo · FORCE 2020", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Juan José Morales · David Gómez · Daniel Pareja · Andrés Velasco · Santiago Molano", options: { breakLine: true, bold: true } },
    { text: "Proyecto Integrador II · Maestría en Ciencia de Datos y Analítica · EAFIT · diciembre de 2026" },
  ], { placeholder: "body" });
  strata(s, 7.3, 0.9, 1.6, 3.9);
  s.addNotes(notes[1].text);
}

// 2. Problema
pres.addSection({ title: "Problema y datos" });
{
  const s = content(2, "Hoy un geólogo lee cada pozo a mano; queremos una primera lectura automática", "Problema y datos");
  s.addImage({ path: path.join(FIG, "contexto_pozo.jpg"), x: 0.5, y: 1.4, w: 5.1, h: 2.85,
    altText: "Esquema: un pozo atraviesa capas, sus curvas y la roca predicha", objectName: "figura" });
  s.addText("De izquierda a derecha: el pozo atraviesa capas; cuatro curvas (radiactividad, densidad, resistividad y sonido); el modelo; la roca predicha. Ilustración generada con IA.",
    { x: 0.5, y: 4.35, w: 5.1, h: 0.65, fontSize: 10, italic: true, color: C.text2, valign: "top", margin: 0, isTextBox: true, objectName: "figura_pie" });
  para(s, [
    "Herramientas bajan por el pozo y miden propiedades físicas cada 15 cm: cada una forma una curva",
    "Ninguna curva identifica la roca sola; el geólogo las combina, como un médico que lee varios exámenes",
    "12 116 mediciones por pozo, en promedio: lento y subjetivo",
  ], 5.85, 1.5, 3.65, 2.6);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.85, y: 4.1, w: 3.65, h: 0.85, rectRadius: 0.08,
    fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "aviso_fondo" });
  s.addText("Solo sirve si funciona en pozos que el modelo nunca vio", { x: 6.0, y: 4.1, w: 3.35, h: 0.85, fontSize: 14,
    bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: "aviso" });
}

// 3. Datos y partición
{
  const s = content(3, "118 pozos públicos; 22 se guardaron bajo llave para un único examen final", "Problema y datos");
  stat(s, 0.5, 1.45, 2.1, "118", "pozos del Mar del Norte (FORCE 2020)", C.text1, "pozos", 1.1);
  stat(s, 0.5, 2.65, 2.1, "1.43 M", "profundidades con su roca interpretada", C.text1, "filas", 1.1);
  stat(s, 0.5, 3.85, 2.1, "61 %", "es lutita: 12 rocas muy desiguales", C.accent1, "lutita", 1.1);
  const blocks = [["76", "pozos para estudiar", "entrenamiento", C.accent2], ["20", "pozos para practicar y decidir", "pliegue 0", C.accent5],
    ["22", "pozos bajo llave, abiertos una sola vez", "prueba", C.accent1]];
  s.addText("Se separan pozos completos, nunca filas de un mismo pozo", { x: 2.9, y: 1.45, w: 6.6, h: 0.4, fontSize: 14,
    bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "particion_titulo" });
  blocks.forEach(([n, txt, tag, col], i) => {
    const x = 2.9 + i * 2.25;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.0, w: 2.05, h: 2.9, rectRadius: 0.1, fill: { color: col },
      line: { color: col }, objectName: `bloque_${tag}` });
    s.addText(n, { x: x + 0.15, y: 2.15, w: 1.75, h: 0.9, fontSize: 40, bold: true, color: C.background1,
      fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: `bloque_${tag}_n` });
    s.addText(txt, { x: x + 0.15, y: 3.1, w: 1.75, h: 1.0, fontSize: 14, color: C.background1, valign: "top",
      margin: 0, isTextBox: true, objectName: `bloque_${tag}_txt` });
    s.addText(tag, { x: x + 0.15, y: 4.35, w: 1.75, h: 0.35, fontSize: 12, italic: true, color: C.background1,
      margin: 0, isTextBox: true, objectName: `bloque_${tag}_rotulo` });
  });
}

// 4. EDA
pres.addSection({ title: "Análisis exploratorio" });
{
  const s = content(4, "Las curvas se parecen a sí mismas hasta decenas de metros; el contexto se fijó por los cambios de roca", "Análisis exploratorio");
  s.addChart(pres.charts.BAR, [{ name: "GR", labels: ["0.15 m", "3.8 m", "19 m", "76 m"], values: [0.991, 0.807, 0.635, 0.374] }], {
    x: 0.5, y: 1.35, w: 4.9, h: 3.7, barDir: "col", chartColors: [HEX.accent2], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.000", dataLabelFontSize: 12, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    showTitle: true, title: "Parecido de una lectura de rayos gamma con otra a…", titleFontSize: 13, titleColor: HEX.dk1,
    titleFontFace: "+mn-lt", catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt",
    valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 1.1, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: false, barGapWidthPct: 60, objectName: "grafico_acf",
  });
  stat(s, 5.8, 1.45, 3.7, "79 %", "de los límites geológicos conocidos coinciden con un cambio detectado; al azar, 24 %", C.accent2, "contactos");
  stat(s, 5.8, 2.95, 3.7, "339 = 51.5 m", "mediciones de contexto, fijadas antes de entrenar cualquier modelo", C.accent1, "ventana");
  s.addText("No hay una distancia a partir de la cual las lecturas dejen de parecerse", { x: 5.8, y: 4.4, w: 3.7, h: 0.6,
    fontSize: 13, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "nota" });
}

// 5. Métrica y referencias
pres.addSection({ title: "Modelado" });
{
  const s = content(5, "No todos los errores cuestan lo mismo, y la logística es la vara a superar", "Modelado");
  const names = ["Arenisca", "Aren. arcillosa", "Lutita", "Sal"];
  const M = [[0, 2, 3.5, 4], [2, 0, 2.375, 3.875], [3.5, 2.375, 0, 4], [4, 3.875, 4, 0]];
  const head = [{ text: "real \\ predicha", options: { bold: true, fontSize: 10, color: HEX.dk2 } }]
    .concat(names.map((n) => ({ text: n, options: { bold: true, fontSize: 11, color: HEX.dk1, align: "center" } })));
  const rows = M.map((r, i) => [{ text: names[i], options: { bold: true, fontSize: 11, color: HEX.dk1 } }].concat(
    r.map((v) => ({ text: String(v), options: { fontSize: 13, align: "center", color: v === 0 ? HEX.dk2 : HEX.dk1,
      fill: { color: v >= 3.8 ? "F3DCC0" : v === 0 ? HEX.lt2 : HEX.lt1 } } }))));
  s.addText("Costo de confundir una roca con otra (matriz de FORCE 2020)", { x: 0.5, y: 1.4, w: 4.6, h: 0.35, fontSize: 13,
    bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "matriz_titulo" });
  s.addTable([head, ...rows], { x: 0.5, y: 1.85, w: 4.6, colW: [1.2, 0.85, 0.85, 0.85, 0.85], rowH: 0.42,
    border: { type: "solid", pt: 0.75, color: "D5DBE1" }, fontFace: THEME.bodyFontFace, objectName: "matriz" });
  s.addText("Puntaje = costo promedio por pozo con signo negativo: 0 es perfecto", { x: 0.5, y: 4.15, w: 4.6, h: 0.6,
    fontSize: 13, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "matriz_nota" });
  s.addChart(pres.charts.BAR, [{ name: "puntaje", labels: ["Siempre lutita", "Markov oculto A", "Markov oculto B", "Regresión logística"],
    values: [-1.221, -1.108, -0.930, -0.920] }], {
    x: 5.4, y: 1.35, w: 4.1, h: 3.7, barDir: "bar", chartColors: [HEX.accent5, HEX.accent5, HEX.accent5, HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 12, dataLabelColor: HEX.dk1,
    dataLabelFontFace: "+mn-lt", showTitle: true, title: "Puntaje en validación cruzada (96 pozos)", titleFontSize: 13,
    titleColor: HEX.dk1, titleFontFace: "+mn-lt", catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12,
    catAxisLabelFontFace: "+mn-lt", catAxisLabelPos: "low", valAxisHidden: true, valAxisMinVal: -1.6, valAxisMaxVal: 0, valGridLine: { style: "none" },
    catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 50, objectName: "grafico_referencias",
  });
}

// 6. CNN y su control
function strip(slide, x, label, sub, seen, color, name) {
  const top = 1.55, h = 3.1, n = 21;
  for (let i = 0; i < n; i++) {
    const inside = Math.abs(i - 10) <= seen;
    slide.addShape(pres.shapes.RECTANGLE, { x, y: top + (h / n) * i, w: 0.55, h: h / n,
      fill: { color: i === 10 ? HEX.accent1 : inside ? color : HEX.lt2 }, line: { color: HEX.lt1, width: 1 }, objectName: `${name}_${i}` });
  }
  slide.addText(label, { x: x + 0.75, y: 2.3, w: 3.0, h: 0.5, fontSize: 16, bold: true, color: C.text1, margin: 0,
    isTextBox: true, objectName: `${name}_rotulo` });
  slide.addText(sub, { x: x + 0.75, y: 2.85, w: 3.0, h: 1.2, fontSize: 14, color: C.text2, valign: "top", margin: 0,
    isTextBox: true, objectName: `${name}_texto` });
}
{
  const s = content(6, "La CNN mira 51.5 m alrededor de cada punto; su gemela con los vecinos tapados es el control", "Modelado");
  strip(s, 0.6, "CNN con contexto", "Filtros que saltan 1, 2, 4, 8… posiciones: cada predicción ve 339 mediciones", 7, HEX.accent2, "cnn");
  strip(s, 5.2, "Gemela sin contexto", "La misma red y el mismo entrenamiento, pero cada predicción ve solo su profundidad", 0, HEX.accent2, "gemela");
  s.addText("Profundidad que se predice", { x: 0.5, y: 4.75, w: 4.0, h: 0.3, fontSize: 11, color: C.accent1, bold: true,
    margin: 0, isTextBox: true, objectName: "leyenda" });
}

// 7. BiLSTM
{
  const s = content(7, "La BiLSTM lee el tramo completo en los dos sentidos, y empata con la CNN", "Modelado");
  for (let i = 0; i < 21; i++) {
    s.addShape(pres.shapes.RECTANGLE, { x: 1.2, y: 1.55 + (3.1 / 21) * i, w: 0.55, h: 3.1 / 21,
      fill: { color: i === 10 ? HEX.accent1 : HEX.accent2 }, line: { color: HEX.lt1, width: 1 }, objectName: `tramo_${i}` });
  }
  s.addShape(pres.shapes.LINE, { x: 0.85, y: 1.6, w: 0, h: 3.0, line: { color: HEX.dk1, width: 2, endArrowType: "triangle" }, objectName: "flecha_baja" });
  s.addShape(pres.shapes.LINE, { x: 2.1, y: 1.6, w: 0, h: 3.0, line: { color: HEX.dk1, width: 2, beginArrowType: "triangle" }, objectName: "flecha_sube" });
  para(s, [
    "Lee el pozo como un texto, medición tras medición, con una memoria que decide qué recordar y qué olvidar",
    "Lo lee dos veces, de arriba abajo y de abajo arriba: cada predicción usa todo el tramo continuo",
  ], 2.7, 1.55, 3.4, 3.0);
  stat(s, 6.4, 1.55, 3.1, "+0.035", "CNN − BiLSTM en los 20 pozos de práctica", C.text1, "empate");
  s.addText("IC [−0.008, 0.087]: incluye el 0, no hay diferencia real", { x: 6.4, y: 2.95, w: 3.1, h: 0.8, fontSize: 13,
    italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "empate_ic" });
}

// 8. AWS
pres.addSection({ title: "Despliegue" });
{
  const s = content(8, "El flujo corre en AWS y reproduce exactamente lo que hicimos en el diseño", "Despliegue");
  s.addImage({ path: path.join(FIG, "etapa9_arquitectura.png"), x: 0.5, y: 1.3, w: 6.3, h: 3.75,
    sizing: { type: "contain", w: 6.3, h: 3.75 }, altText: "Arquitectura del flujo en AWS", objectName: "arquitectura" });
  const chips = [["1.0", "concordancia CPU = GPU"], ["v1", "modelo registrado y aprobado"], ["USD 0", "costo de la ejecución"]];
  chips.forEach(([v, t], i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.05, y: 1.35 + i * 1.0, w: 2.45, h: 0.85, rectRadius: 0.08,
      fill: { color: C.background2 }, line: { color: C.background2 }, objectName: `chip_${i}` });
    s.addText([{ text: v, options: { fontSize: 20, bold: true, color: HEX.accent2, breakLine: true } },
      { text: t, options: { fontSize: 11, color: HEX.dk2 } }],
      { x: 7.2, y: 1.38 + i * 1.0, w: 2.2, h: 0.8, margin: 0, valign: "middle", isTextBox: true, objectName: `chip_${i}_txt` });
  });
  s.addText("Pendiente: llevar a AWS la limpieza de los datos", { x: 7.05, y: 4.4, w: 2.45, h: 0.6, fontSize: 12,
    italic: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "pendiente" });
}

// 9. Resultados
pres.addSection({ title: "Resultados" });
{
  const s = content(9, "En el diseño las redes ganan; en pozos nuevos quedan dentro del margen de la logística", "Resultados");
  s.addImage({ path: path.join(FIG, "etapa10_pliegue0_prueba.png"), x: 0.4, y: 1.3, w: 6.3, h: 3.15,
    altText: "Puntaje por modelo en el pliegue 0 y en la prueba con IC 95 %", objectName: "figura_resultados" });
  stat(s, 6.95, 1.35, 2.55, "+0.386", "CNN frente a siempre lutita en la prueba: real, gana en 20 de 22", C.accent6, "vs_constante");
  stat(s, 6.95, 2.8, 2.55, "+0.050", "CNN frente a la logística: IC [−0.134, 0.190], incluye el 0", C.accent1, "vs_logistica");
  s.addText("Más a la derecha es mejor; las barras son el IC 95 %", { x: 0.5, y: 4.55, w: 6.2, h: 0.4, fontSize: 12,
    italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "lectura" });
}

// 10. De dónde viene la ganancia
{
  const s = content(10, "Casi toda la ganancia viene de combinar mejor las curvas, no de mirar a los vecinos", "Resultados");
  const tiles = [["+0.141", "red sin contexto frente a la logística", "pozos de práctica", C.accent2],
    ["+0.033", "lo que agrega mirar a los vecinos", "pozos de práctica", C.accent1],
    ["+0.0004", "lo que agrega mirar a los vecinos", "examen final (22 pozos)", C.accent5]];
  tiles.forEach(([v, t, tag, col], i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: 2.85, h: 2.6, rectRadius: 0.1, fill: { color: C.background2 },
      line: { color: C.background2 }, objectName: `cifra_${i}_fondo` });
    s.addText(v, { x: x + 0.2, y: 1.75, w: 2.45, h: 0.95, fontSize: 40, bold: true, color: col, fontFace: THEME.headFontFace,
      margin: 0, isTextBox: true, objectName: `cifra_${i}` });
    s.addText(t, { x: x + 0.2, y: 2.75, w: 2.45, h: 0.8, fontSize: 15, color: C.text1, valign: "top", margin: 0,
      isTextBox: true, objectName: `cifra_${i}_texto` });
    s.addText(tag, { x: x + 0.2, y: 3.6, w: 2.45, h: 0.4, fontSize: 12, italic: true, color: C.text2, margin: 0,
      isTextBox: true, objectName: `cifra_${i}_rotulo` });
  });
  s.addText("Sin la gemela sin contexto, le habríamos atribuido al contexto una mejora que no era suya", { x: 0.5, y: 4.45,
    w: 9.0, h: 0.5, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true, objectName: "conclusion" });
}

// 11. Error y confianza
{
  const s = content(11, "El modelo falla donde las rocas se parecen, y sabe cuándo dudar", "Resultados");
  stat(s, 0.5, 1.5, 4.1, "40 %", "del error está en un solo par: arenisca arcillosa y lutita, la frontera más difusa", C.accent1, "par");
  para(s, [
    "Cada capa predicha recibe una confianza alta, media o baja, publicada con la predicción",
    "Alerta de monitoreo: más del 40 % del espesor de un pozo con confianza baja",
  ], 0.5, 3.05, 4.1, 1.9);
  s.addChart(pres.charts.BAR, [{ name: "error encontrado", labels: ["Revisión al azar", "Según la confianza"], values: [20, 43] }], {
    x: 5.0, y: 1.35, w: 4.5, h: 3.7, barDir: "col", chartColors: [HEX.accent5, HEX.accent2], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0\"%\"", dataLabelFontSize: 14, dataLabelColor: HEX.dk1,
    dataLabelFontFace: "+mn-lt", showTitle: true, title: "Error encontrado al revisar el 20 % del espesor", titleFontSize: 13,
    titleColor: HEX.dk1, titleFontFace: "+mn-lt", catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12,
    catAxisLabelFontFace: "+mn-lt", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 50, valGridLine: { style: "none" },
    catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 60, objectName: "grafico_confianza",
  });
}

// 12. Conclusiones
pres.addSection({ title: "Conclusiones" });
{
  const s = pres.addSlide({ masterName: "OSCURA", sectionTitle: "Conclusiones" });
  s.addText("No se pudo demostrar que el contexto ayude; queda un método que no se engaña", { placeholder: "title" });
  s.addText([
    { text: "Prueba de uso único y decisiones escritas antes de ver resultados", options: { bullet: { indent: 14 }, breakLine: true, paraSpaceAfter: 6 } },
    { text: "Una gemela sin contexto que muestra de dónde viene la ganancia", options: { bullet: { indent: 14 }, breakLine: true, paraSpaceAfter: 6 } },
    { text: "Un sistema reproducible en AWS que entrega la roca con su confianza", options: { bullet: { indent: 14 } } },
  ], { placeholder: "body" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.7, y: 1.6, w: 2.8, h: 2.4, rectRadius: 0.1, fill: { color: C.accent1 },
    line: { color: C.accent1 }, objectName: "siguiente_fondo" });
  s.addText([{ text: "Siguiente paso", options: { fontSize: 13, color: HEX.lt1, breakLine: true } },
    { text: "Más pozos de prueba", options: { fontSize: 22, bold: true, color: HEX.lt1, breakLine: true } },
    { text: "es lo que hoy limita la conclusión", options: { fontSize: 13, color: HEX.lt1 } }],
    { x: 6.9, y: 1.75, w: 2.4, h: 2.1, margin: 0, valign: "middle", isTextBox: true, objectName: "siguiente" });
  s.addNotes(notes[12].text);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log(OUT);
})();
