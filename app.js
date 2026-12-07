const IMG_SIZE = 64;
let sesion = null;
let clases = [];

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

async function iniciar() {
  try {
    clases = await (await fetch("clases.json")).json();
    sesion = await ort.InferenceSession.create("modelo_frutas.onnx");
    document.getElementById("resultado").textContent = "Listo. Toma una foto.";
  } catch (e) {
    document.getElementById("resultado").textContent = "Error al cargar el modelo: " + e.message;
  }
}

function preprocesar(img) {
  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);   // igual que Resize((64,64))
  const px = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;

  // Formato [1, 3, 64, 64], normalizado (x/255 - 0.5) / 0.5, igual que en el entrenamiento
  const n = IMG_SIZE * IMG_SIZE;
  const datos = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    datos[i]         = (px[i * 4]     / 255 - 0.5) / 0.5;  // R
    datos[n + i]     = (px[i * 4 + 1] / 255 - 0.5) / 0.5;  // G
    datos[2 * n + i] = (px[i * 4 + 2] / 255 - 0.5) / 0.5;  // B
  }
  return new ort.Tensor("float32", datos, [1, 3, IMG_SIZE, IMG_SIZE]);
}

function softmax(v) {
  const m = Math.max(...v);
  const e = v.map(x => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(x => x / s);
}

async function predecir(img) {
  const salida = await sesion.run({ input: preprocesar(img) });
  const probs = softmax(Array.from(salida.output.data));
  const orden = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);

  document.getElementById("resultado").textContent =
    `${clases[orden[0][1]]} (${(orden[0][0] * 100).toFixed(1)}%)`;
  document.getElementById("otros").textContent = orden.slice(1, 3)
    .map(([p, i]) => `${clases[i]} ${(p * 100).toFixed(1)}%`).join(" · ");
}

document.getElementById("btn").onclick = () => document.getElementById("foto").click();

document.getElementById("foto").onchange = (ev) => {
  const archivo = ev.target.files[0];
  if (!archivo || !sesion) return;
  const img = document.getElementById("vista");
  img.onload = () => { img.hidden = false; predecir(img); };
  img.src = URL.createObjectURL(archivo);
};

iniciar();