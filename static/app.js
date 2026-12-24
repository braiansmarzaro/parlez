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

// Vercel rejects request bodies over 4.5 MB: at 32 kbps this allows about 18 minutes of speech.
const AUDIO_BITS_PER_SECOND = 32_000;
const MP3_SAMPLE_RATE = 44_100;

const KEY_STORAGE = "parlez-gemini-key";
const keyForm = document.querySelector("#key-form");
const keyInput = document.querySelector("#key-input");
const keyStatus = document.querySelector("#key-status");
const keyRemove = document.querySelector("#key-remove");

let needsKey = { analysisNeedsKey: true, transcriptionNeedsKey: true };
let mediaRecorder;
let audioChunks = [];
let timerInterval;
let startedAt;
let recordingBlob;
let retryTranscription = false;

function setStatus(message) {
  statusText.textContent = message;
}

function getKey() {
  return localStorage.getItem(KEY_STORAGE) || "";
}

function keyHeaders() {
  const key = getKey();
  return key ? { "X-Gemini-Key": key } : {};
}

function renderKey(message) {
  const hasKey = Boolean(getKey());
  keyForm.hidden = hasKey;
  keyRemove.hidden = !hasKey;
  keyInput.value = "";
  keyStatus.textContent = message || (hasKey
    ? "Clé enregistrée dans ce navigateur"
    : needsKey.analysisNeedsKey
      ? "Ajoutez votre clé pour utiliser Gemini"
      : "Facultative : ce serveur local a déjà une clé");
}

function askForKey(message) {
  localStorage.removeItem(KEY_STORAGE);
  renderKey(message);
  keyInput.focus();
}

function updateTimer() {
  const elapsedSeconds = Math.floor((Date.now() - startedAt) / 1000);
  const minutes = String(Math.floor(elapsedSeconds / 60)).padStart(2, "0");
  const seconds = String(elapsedSeconds % 60).padStart(2, "0");
  timer.textContent = `${minutes}:${seconds}`;
}

function getAudioExtension(mimeType) {
  if (mimeType.includes("ogg")) return "ogg";
  if (mimeType.includes("mp4")) return "m4a";
  if (mimeType.includes("wav")) return "wav";
  return "webm";
}

async function encodeMp3(recording) {
  const context = new OfflineAudioContext(1, 1, MP3_SAMPLE_RATE);
  const audio = await context.decodeAudioData(await recording.arrayBuffer());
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
  if (needsKey.transcriptionNeedsKey && !getKey()) {
    setStatus("Ajoutez d'abord votre clé API Gemini.");
    askForKey();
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

    mediaRecorder = new MediaRecorder(stream, {
      audioBitsPerSecond: AUDIO_BITS_PER_SECOND,
      ...(preferredType && { mimeType: preferredType }),
    });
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

async function transcribeRecording(recording) {
  retryTranscription = false;
  recordButton.disabled = true;
  recordLabel.textContent = "Patientez";
  setStatus("Transcription de votre enregistrement en cours...");
  const formData = new FormData();
  formData.append("audio", recording, `recording.${getAudioExtension(recording.type)}`);

  try {
    const response = await fetch("/api/transcribe", { method: "POST", headers: keyHeaders(), body: formData });
    if (response.status === 413) throw new Error("L'enregistrement est trop volumineux.");
    const result = await response.json();
    if (response.status === 401) {
      retryTranscription = true;
      askForKey(result.detail);
      throw new Error("Enregistrez une clé valide : votre enregistrement sera transcrit sans recommencer.");
    }
    if (!response.ok) throw new Error(result.detail || "La transcription a échoué.");

    transcript.value = result.transcript;
    copyButton.disabled = !result.transcript;
    analyzeButton.disabled = !result.transcript;
    setStatus(result.transcript ? "Transcription prête" : "Aucune parole détectée. Veuillez réessayer.");
  } catch (error) {
    setStatus(error instanceof TypeError || error instanceof SyntaxError ? "La transcription a échoué. Vérifiez votre connexion et réessayez." : error.message || "La transcription a échoué. Veuillez réessayer.");
  } finally {
    recordButton.disabled = false;
    recordLabel.textContent = "Enregistrer";
    recordButton.setAttribute("aria-label", "Démarrer l'enregistrement");
  }
}

keyForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const key = keyInput.value.trim();
  if (!/^[\w.-]{20,200}$/.test(key)) {
    keyStatus.textContent = "Cette clé ne semble pas valide. Collez-la en entier.";
    return;
  }
  localStorage.setItem(KEY_STORAGE, key);
  renderKey();
  if (retryTranscription && recordingBlob) transcribeRecording(recordingBlob);
  else if (!recordingBlob) setStatus("Prêt à enregistrer");
});

keyRemove.addEventListener("click", () => askForKey("Clé supprimée de ce navigateur"));

fetch("/api/config")
  .then((response) => response.json())
  .then((config) => { needsKey = config; })
  .catch(() => {})
  .finally(() => renderKey());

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
      headers: { "Content-Type": "application/json", ...keyHeaders() },
      body: JSON.stringify({ transcript: text }),
    });
    const result = await response.json();
    if (response.status === 401) askForKey(result.detail);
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