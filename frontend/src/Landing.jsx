const POINTS = [
  [200, 390], [150, 362], [112, 320], [80, 282], [52, 248],
  [158, 262], [140, 190], [130, 138], [122, 88],
  [204, 250], [203, 170], [202, 112], [201, 56],
  [248, 262], [264, 190], [273, 140], [281, 94],
  [284, 292], [314, 240], [334, 204], [354, 168],
];
const CHAINS = [
  [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16],
  [0, 17, 18, 19, 20], [5, 9, 13, 17],
];

const STEPS = [
  ["Record", "Sign one word in front of your webcam.", "coral"],
  ["Track", "MediaPipe finds points on your hands, face and body.", "sun"],
  ["Recognize", "A Transformer model studies how those points move.", "mint"],
  ["Read", "See the top 3 words with confidence scores.", "lilac"],
];

const WORDS = ["book", "drink", "computer", "before", "chair", "go", "clothes", "who", "candy", "cousin"];

const line = (chain) => chain.map((i) => POINTS[i].join(",")).join(" ");

function Hand() {
  return (
    <svg viewBox="0 0 400 456" role="img" aria-label="Hand with tracking points">
      <circle cx="205" cy="230" r="190" className="halo" />
      <g className="skin">
        <path d="M200 395 150 362 158 262 204 250 248 262 284 292Z" />
        {[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]].map((c) => (
          <polyline key={c[0]} points={line(c)} />
        ))}
        <path d="M172 372 232 372 240 425 164 425Z" />
      </g>
      <g className="bones">
        {CHAINS.map((c) => <polyline key={c.join("-")} points={line(c)} />)}
      </g>
      <g className="joints">
        {POINTS.map(([x, y], i) => <circle key={i} cx={x} cy={y} r="7" />)}
      </g>
    </svg>
  );
}

export default function Landing({ onStart }) {
  return (
    <div className="app">
      <div className="hero">
        <nav>
          <div className="brand">
            <span className="logo">SB</span>
            <h1>SignBridge</h1>
          </div>
          <button className="pill" onClick={onStart}>Try it</button>
        </nav>

        <div className="hero-body">
          <div>
            <span className="chip">Deep learning project</span>
            <h2>Your hands speak. <em>We write it down.</em></h2>
            <p>
              SignBridge recognizes 100 American Sign Language words from your webcam
              and shows them as text you can read, copy or hear.
            </p>
            <button className="record" onClick={onStart}>Start recognizing</button>
            <small>Your camera opens only after you click.</small>
          </div>
          <div className="art">
            <Hand />
            <span className="float one">drink</span>
            <span className="float two">book</span>
          </div>
        </div>
      </div>

      <h3 className="title">How it works</h3>
      <section className="steps">
        {STEPS.map(([title, body, color], i) => (
          <article className={color} key={title}>
            <span>{i + 1}</span>
            <h4>{title}</h4>
            <p>{body}</p>
          </article>
        ))}
      </section>

      <section className="words">
        <h3 className="title">Words you can try</h3>
        <div>{WORDS.map((w) => <span key={w}>{w}</span>)}</div>
        <p>A student prototype: one word at a time, not full sentences, and not a replacement for an interpreter.</p>
      </section>
    </div>
  );
}