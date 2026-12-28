import { useState } from "react";
import Landing from "./Landing.jsx";
import Recognizer from "./Recognizer.jsx";

export default function App() {
  const [testing, setTesting] = useState(false);

  return testing ? (
    <Recognizer onBack={() => setTesting(false)} />
  ) : (
    <Landing onStart={() => setTesting(true)} />
  );
}