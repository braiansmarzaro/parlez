const recordButton = document.querySelector("#record-button");
const recordLabel = document.querySelector("#record-label");
const statusText = document.querySelector("#status");
const timer = document.querySelector("#timer");
const transcript = document.querySelector("#transcript");
const copyButton = document.querySelector("#copy-button");
const downloadButton = document.querySelector("#download-button");
const analyzeButton = document.querySelector("#analyze-button");
const analysisSection = document.querySelector("#analysis-section");
const analysisStatus = document.querySelector("#analysis-status");
const analysisOutput = document.querySelector("#analysis-output");

const MP3_SAMPLE_RATE = 44_100;
// Whisper works at 16 kHz. Short WAV parts stay under Vercel's 4.5 MB and 300-second request limits.
const SPEECH_SAMPLE_RATE = 16_000;
const PART_SECONDS = 60;

const ACCESS_STORAGE = "parlez-access";
const keySection = document.querySelector("#key-section");
const keyForm = document.querySelector("#key-form");
const keyStatus = document.querySelector("#key-status");
const keyRemove = document.querySelector("#key-remove");

let accessRequired = true;
let mediaRecorder;
let audioChunks = [];
let timerInterval;
let startedAt;
let recordingBlob;
let retryTranscription = false;

function setStatus(message) {
  statusText.textContent = message;
}

const PROVIDERS = {
  openai: { name: "OpenAI", model: "gpt-6-luna", keyPage: "https://platform.openai.com/api-keys" },
  gemini: { name: "Gemini", model: "gemini-3.5-flash-lite", keyPage: "https://aistudio.google.com/apikey" },
  azure: { name: "Azure", model: "gpt-6-luna", keyPage: "https://ai.azure.com" },
};

// Either { type: "code", code } or { type: <provider>, key, model, endpoint (Azure only) }.
function getAccess() {
  try {
    return JSON.parse(localStorage.getItem(ACCESS_STORAGE));
  } catch {
    return null;
  }
}

function accessHeaders(access = getAccess()) {
  if (access?.type === "code") return { "X-Access-Code": access.code };
  if (access) {
    return {
      "X-Provider": access.type,
      "X-Provider-Key": access.key,
      "X-Provider-Model": access.model,
      ...(access.endpoint && { "X-Provider-Endpoint": access.endpoint }),
    };
  }
  return {};
}

function showAccessFields() {
  const fields = keyForm.elements;
  const usesCode = fields["access-type"].value === "code";
  const provider = fields.provider.value;
  document.querySelector("#code-fields").hidden = !usesCode;
  document.querySelector("#provider-fields").hidden = usesCode;
  fields.endpoint.hidden = provider !== "azure";
  fields.model.placeholder = provider === "azure" ? "Nom du déploiement" : "Modèle";
  document.querySelector("#key-link").href = PROVIDERS[provider].keyPage;
}

function chooseProvider(provider) {
  keyForm.elements.provider.value = provider;
  keyForm.elements.model.value = PROVIDERS[provider].model;
}

function renderAccess(message) {
  const access = getAccess();
  keySection.hidden = !accessRequired;
  keyForm.hidden = Boolean(access);
  keyRemove.hidden = !access;
  showAccessFields();
  const provider = PROVIDERS[access?.type];
  const accepted = provider ? `Vous utilisez votre propre clé ${provider.name}` : "Accès autorisé par code";
  keyStatus.textContent = message || (access ? accepted : "Choisissez une option pour utiliser Parlez");
}

// Forgets the saved access but keeps the non-secret fields filled in, to make a correction easy.
function askForAccess(message) {
  const access = getAccess();
  localStorage.removeItem(ACCESS_STORAGE);
  if (access) {
    keyForm.reset();
    keyForm.elements["access-type"].value = access.type === "code" ? "code" : "key";
    chooseProvider(PROVIDERS[access.type] ? access.type : "openai");
    if (access.model) keyForm.elements.model.value = access.model;
    keyForm.elements.endpoint.value = access.endpoint || "";
  }
  renderAccess(message);
  keyForm.elements[keyForm.elements["access-type"].value].focus();
}

function updateTimer() {
  const elapsedSeconds = Math.floor((Date.now() - startedAt) / 1000);
  const minutes = String(Math.floor(elapsedSeconds / 60)).padStart(2, "0");
  const seconds = String(elapsedSeconds % 60).padStart(2, "0");
  timer.textContent = `${minutes}:${seconds}`;
}

async function decodeAudio(recording, sampleRate) {
  const context = new OfflineAudioContext(1, 1, sampleRate);
  return context.decodeAudioData(await recording.arrayBuffer());
}

// Cuts at the quietest moment near the end of each part, to avoid splitting a word.
function splitSpeech(samples) {
  const partLength = PART_SECONDS * SPEECH_SAMPLE_RATE;
  const searchLength = 8 * SPEECH_SAMPLE_RATE;
  const windowLength = SPEECH_SAMPLE_RATE / 5;
  const parts = [];
  let start = 0;

  while (samples.length - start > partLength) {
    const end = start + partLength;
    let cut = end;
    let quietest = Infinity;
    for (let from = end - searchLength; from + windowLength <= end; from += windowLength / 2) {
      let energy = 0;
      for (let i = from; i < from + windowLength; i += 1) energy += samples[i] ** 2;
      if (energy < quietest) {
        quietest = energy;
        cut = from + windowLength / 2;
      }
    }
    parts.push(samples.subarray(start, cut));
    start = cut;
  }

  parts.push(samples.subarray(start));
  return parts;
}

function encodeWav(samples) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const writeText = (offset, text) => [...text].forEach((char, i) => view.setUint8(offset + i, char.charCodeAt(0)));

  writeText(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, SPEECH_SAMPLE_RATE, true);
  view.setUint32(28, SPEECH_SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true));
  return new Blob([view], { type: "audio/wav" });
}

async function encodeMp3(recording) {
  const audio = await decodeAudio(recording, MP3_SAMPLE_RATE);
  const samples = audio.getChannelData(0);
  const worker = new Worker("/mp3-worker.js");

  try {
    return await new Promise((resolve, reject) => {
      worker.addEventListener("message", (event) => resolve(event.data));
      worker.addEventListener("error", () => reject(new Error("La conversion en MP3 a échoué.")));
      worker.postMessage({ samples, sampleRate: audio.sampleRate });
    });
  } finally {
    worker.terminate();
  }
}

async function startRecording() {
  if (accessRequired && !getAccess()) {
    setStatus("Choisissez d'abord comment accéder à Parlez.");
    askForAccess();
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    setStatus("Ce navigateur ne prend pas en charge l'enregistrement audio.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const preferredType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "";

    mediaRecorder = new MediaRecorder(stream, preferredType ? { mimeType: preferredType } : undefined);
    audioChunks = [];
    recordingBlob = undefined;
    retryTranscription = false;
    downloadButton.disabled = true;
    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data.size > 0) audioChunks.push(event.data);
    });
    mediaRecorder.addEventListener("stop", () => submitRecording(stream), { once: true });
    mediaRecorder.start();

    startedAt = Date.now();
    timer.textContent = "00:00";
    timerInterval = window.setInterval(updateTimer, 1000);
    document.body.classList.add("is-recording");
    recordLabel.textContent = "Arrêter";
    recordButton.setAttribute("aria-label", "Arrêter l'enregistrement");
    setStatus("Écoute en français...");
  } catch (error) {
    setStatus(error.name === "NotAllowedError" ? "L'accès au microphone a été refusé." : "Impossible d'accéder à votre microphone.");
  }
}

function stopRecording() {
  window.clearInterval(timerInterval);
  document.body.classList.remove("is-recording");
  recordButton.disabled = true;
  recordLabel.textContent = "Patientez";
  setStatus("Transcription de votre enregistrement en cours...");
  mediaRecorder.stop();
}

async function submitRecording(stream) {
  stream.getTracks().forEach((track) => track.stop());
  const mimeType = mediaRecorder.mimeType || "audio/webm";
  recordingBlob = new Blob(audioChunks, { type: mimeType });
  downloadButton.disabled = false;
  await transcribeRecording(recordingBlob);
}

async function transcribePart(samples) {
  const formData = new FormData();
  formData.append("audio", encodeWav(samples), "recording.wav");
  const response = await fetch("/api/transcribe", { method: "POST", headers: accessHeaders(), body: formData });
  const result = await response.json();

  if (response.status === 401) {
    retryTranscription = true;
    askForAccess(result.detail);
    throw new Error("Corrigez votre accès : votre enregistrement sera transcrit sans recommencer.");
  }
  if (!response.ok) throw new Error(result.detail || "La transcription a échoué.");
  return result.transcript;
}

async function transcribeRecording(recording) {
  retryTranscription = false;
  recordButton.disabled = true;
  recordLabel.textContent = "Patientez";
  setStatus("Transcription de votre enregistrement en cours...");

  try {
    const audio = await decodeAudio(recording, SPEECH_SAMPLE_RATE);
    const parts = splitSpeech(audio.getChannelData(0));
    const texts = [];

    for (const [index, part] of parts.entries()) {
      if (parts.length > 1) setStatus(`Transcription en cours... partie ${index + 1} sur ${parts.length}`);
      const text = await transcribePart(part);
      if (text) texts.push(text);
      transcript.value = texts.join(" ");
    }

    const hasTranscript = texts.length > 0;
    copyButton.disabled = !hasTranscript;
    analyzeButton.disabled = !hasTranscript;
    setStatus(hasTranscript ? "Transcription prête" : "Aucune parole détectée. Veuillez réessayer.");
  } catch (error) {
    setStatus(error instanceof TypeError || error instanceof SyntaxError ? "La transcription a échoué. Vérifiez votre connexion et réessayez." : error.message || "La transcription a échoué. Veuillez réessayer.");
  } finally {
    recordButton.disabled = false;
    recordLabel.textContent = "Enregistrer";
    recordButton.setAttribute("aria-label", "Démarrer l'enregistrement");
  }
}

chooseProvider("openai");
keyForm.addEventListener("change", (event) => {
  if (event.target.name === "provider") chooseProvider(event.target.value);
  showAccessFields();
});

keyForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = (name) => keyForm.elements[name].value.trim();
  const provider = value("provider");
  const access = value("access-type") === "code"
    ? { type: "code", code: value("code") }
    : {
      type: provider,
      key: value("key"),
      model: value("model"),
      ...(provider === "azure" && { endpoint: value("endpoint") }),
    };
  if (Object.values(access).some((field) => !field)) {
    keyStatus.textContent = "Remplissez tous les champs.";
    return;
  }

  const submitButton = keyForm.querySelector("button");
  submitButton.disabled = true;
  keyStatus.textContent = "Vérification...";
  try {
    const response = await fetch("/api/access", { headers: accessHeaders(access) });
    if (!response.ok) {
      const result = await response.json();
      keyStatus.textContent = typeof result.detail === "string" ? result.detail : "Ces informations ne sont pas valides.";
      return;
    }
  } catch {
    keyStatus.textContent = "Vérification impossible. Vérifiez vos informations et votre connexion.";
    return;
  } finally {
    submitButton.disabled = false;
  }

  localStorage.setItem(ACCESS_STORAGE, JSON.stringify(access));
  keyForm.reset();
  chooseProvider("openai");
  renderAccess();
  if (retryTranscription && recordingBlob) transcribeRecording(recordingBlob);
  else if (!recordingBlob) setStatus("Prêt à enregistrer");
});

keyRemove.addEventListener("click", () => askForAccess("Accès supprimé de ce navigateur"));

localStorage.removeItem("parlez-gemini-key"); // Left over from the version that used visitors' Gemini keys.
fetch("/api/config")
  .then((response) => response.json())
  .then((config) => { accessRequired = config.accessRequired; })
  .catch(() => {})
  .finally(() => renderAccess());

recordButton.addEventListener("click", () => {
  if (mediaRecorder?.state === "recording") stopRecording();
  else startRecording();
});

copyButton.addEventListener("click", async () => {
  await navigator.clipboard.writeText(transcript.value);
  copyButton.textContent = "Copié";
  window.setTimeout(() => { copyButton.textContent = "Copier"; }, 1400);
});

transcript.addEventListener("input", () => {
  const hasTranscript = Boolean(transcript.value.trim());
  copyButton.disabled = !hasTranscript;
  analyzeButton.disabled = !hasTranscript;
});

analyzeButton.addEventListener("click", async () => {
  const text = transcript.value.trim();
  if (!text) return;

  analysisSection.hidden = false;
  analysisOutput.textContent = "";
  analysisStatus.textContent = "Analyse en cours...";
  analyzeButton.disabled = true;
  analyzeButton.textContent = "Analyse en cours...";

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...accessHeaders() },
      body: JSON.stringify({ transcript: text }),
    });
    const result = await response.json();
    if (response.status === 401) askForAccess(result.detail);
    if (!response.ok) throw new Error(result.detail || "L'analyse a échoué.");

    analysisOutput.textContent = result.analysis;
    analysisStatus.textContent = "Analyse terminée";
    analysisSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    analysisStatus.textContent = "Analyse indisponible";
    analysisOutput.textContent = error instanceof TypeError || error instanceof SyntaxError ? "L'analyse a échoué. Vérifiez votre connexion et réessayez." : error.message || "L'analyse a échoué. Veuillez réessayer.";
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyser à nouveau";
  }
});

downloadButton.addEventListener("click", async () => {
  if (!recordingBlob) return;

  const recording = recordingBlob;
  downloadButton.disabled = true;
  downloadButton.textContent = "Conversion en cours...";

  try {
    const recordingUrl = URL.createObjectURL(await encodeMp3(recording));
    const link = document.createElement("a");
    const timestamp = new Date().toISOString().replaceAll(":", "-").replace(".", "-");
    link.href = recordingUrl;
    link.download = `parlez-enregistrement-${timestamp}.mp3`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(recordingUrl), 60_000);
  } catch (error) {
    setStatus("La conversion en MP3 a échoué. Veuillez réessayer.");
  } finally {
    if (recordingBlob === recording) downloadButton.disabled = false;
    downloadButton.textContent = "Télécharger le MP3";
  }
});