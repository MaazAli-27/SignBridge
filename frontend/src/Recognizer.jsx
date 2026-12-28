import { useEffect, useRef, useState } from "react";

const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
const API = `${BASE.replace(/\/$/, "")}/predict`;
const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/";

const part = (landmarks, count) =>
  Array.from({ length: count }, (_, i) =>
    landmarks ? [landmarks[i].x, landmarks[i].y] : [null, null]
  );

const LABELS = {
  loading: "Starting camera",
  idle: "Ready",
  countdown: "Get ready",
  recording: "Recording",
  predicting: "Analyzing",
};

let tracker;

const getTracker = () => {
  if (!tracker) {
    tracker = new window.Holistic({ locateFile: (f) => CDN + f });
    tracker.setOptions({ modelComplexity: 1, refineFaceLandmarks: false });
  }
  return tracker;
};

export default function Recognizer({ onBack }) {
  const video = useRef(null);
  const frames = useRef([]);
  const recording = useRef(false);
  const timer = useRef(null);
  const [phase, setPhase] = useState("loading");
  const [count, setCount] = useState(0);
  const [hands, setHands] = useState(false);
  const [results, setResults] = useState([]);
  const [sentence, setSentence] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(BASE).catch(() => {});
    let running = true;
    let stream;
    const holistic = getTracker();
    holistic.onResults((r) => {
      if (!running) return;
      setPhase((p) => (p === "loading" ? "idle" : p));
      setHands(Boolean(r.leftHandLandmarks || r.rightHandLandmarks));
      if (!recording.current) return;
      frames.current.push([
        ...part(r.faceLandmarks, 468),
        ...part(r.leftHandLandmarks, 21),
        ...part(r.poseLandmarks, 33),
        ...part(r.rightHandLandmarks, 21),
      ]);
    });

    const loop = async () => {
      if (!running) return;
      if (video.current.readyState >= 2) await holistic.send({ image: video.current });
      requestAnimationFrame(loop);
    };

    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480 } })
      .then(async (s) => {
        stream = s;
        if (!running) return s.getTracks().forEach((t) => t.stop());
        video.current.srcObject = s;
        await video.current.play();
        loop();
      })
      .catch((e) => setError(`Camera error: ${e.message}`));

    return () => {
      running = false;
      clearInterval(timer.current);
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const start = () => {
    setError("");
    setResults([]);
    setPhase("countdown");
    let left = 3;
    setCount(left);
    timer.current = setInterval(() => {
      left -= 1;
      setCount(left);
      if (left === 0) {
        clearInterval(timer.current);
        frames.current = [];
        recording.current = true;
        setPhase("recording");
      }
    }, 700);
  };

  const stop = async () => {
    recording.current = false;
    setPhase("predicting");
    try {
      const res = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frames: frames.current }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail);
      setResults(data);
      setSentence((s) => [...s, data[0].word]);
    } catch (e) {
      setError(e.message);
    }
    setPhase("idle");
  };

  const toggle = () => {
    if (phase === "idle") start();
    else if (phase === "recording") stop();
  };

  useEffect(() => {
    const onKey = (e) => {
      if (e.code !== "Space" || e.repeat) return;
      e.preventDefault();
      toggle();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const text = sentence.join(" ");

  const speak = () => {
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  };

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="logo">SB</span>
          <div>
            <h1>SignBridge</h1>
            <p>American Sign Language to text</p>
          </div>
        </div>
        <button className="ghost" onClick={onBack}>← Home</button>
      </header>

      <main>
        <section className="stage">
          <div className={`frame ${phase}`}>
            <video ref={video} muted playsInline />
            <span className="badge"><i />{LABELS[phase]}</span>
            <span className={`badge hand ${hands ? "on" : ""}`}>
              <i />{hands ? "Hand detected" : "No hand"}
            </span>
            {phase === "countdown" && <div className="countdown">{count}</div>}
          </div>
          <button
            className={`record ${phase === "recording" ? "stop" : ""}`}
            onClick={(e) => { e.currentTarget.blur(); toggle(); }}
            disabled={phase !== "idle" && phase !== "recording"}
          >
            {phase === "recording" ? "Stop" : "Record sign"}
          </button>
          <p className="hint">Or press <kbd>Space</kbd>. Keep your head and shoulders in view.</p>
          {error && <p className="error">{error}</p>}
        </section>

        <aside>
          <section className="card">
            <h2>Prediction</h2>
            {results.length ? (
              <>
                <p className="word">{results[0].word}</p>
                {results.map((r) => (
                  <div className="row" key={r.word}>
                    <div><span>{r.word}</span><span>{(r.confidence * 100).toFixed(1)}%</span></div>
                    <div className="bar"><b style={{ width: `${r.confidence * 100}%` }} /></div>
                  </div>
                ))}
              </>
            ) : (
              <p className="empty">Record a sign to see the result.</p>
            )}
          </section>

          <section className="card">
            <h2>Transcript</h2>
            <p className={text ? "transcript" : "empty"}>{text || "Your words appear here."}</p>
            <div className="actions">
              <button onClick={speak} disabled={!text}>Speak</button>
              <button onClick={() => navigator.clipboard.writeText(text)} disabled={!text}>Copy</button>
              <button onClick={() => setSentence((s) => s.slice(0, -1))} disabled={!text}>Undo</button>
              <button onClick={() => { setSentence([]); setResults([]); }} disabled={!text}>Clear</button>
            </div>
          </section>
        </aside>
      </main>
    </div>
  );
}