import { useMemo, useState } from "react";
import {
  INTERVIEW_CATEGORIES,
  INTERVIEW_QUESTIONS,
  type Category,
  type InterviewQuestion,
} from "../lib/interviewQuestions";

type Phase = "setup" | "live" | "result";

interface AnswerRecord {
  question: InterviewQuestion;
  chosen: number;
  correct: boolean;
}

const DIFF_COLOR: Record<string, string> = {
  Easy: "var(--accent)",
  Medium: "var(--warn)",
  Hard: "var(--danger)",
};

export default function Interview() {
  const [phase, setPhase] = useState<Phase>("setup");
  const [category, setCategory] = useState<Category | "All">("All");
  const [count, setCount] = useState(8);
  const [questions, setQuestions] = useState<InterviewQuestion[]>([]);
  const [idx, setIdx] = useState(0);
  const [picked, setPicked] = useState<number | null>(null);
  const [records, setRecords] = useState<AnswerRecord[]>([]);
  const [showExplanations, setShowExplanations] = useState(true);

  const pool = useMemo(
    () => (category === "All" ? INTERVIEW_QUESTIONS : INTERVIEW_QUESTIONS.filter((q) => q.category === category)),
    [category],
  );

  const start = () => {
    const shuffled = [...pool].sort(() => Math.random() - 0.5).slice(0, Math.min(count, pool.length));
    setQuestions(shuffled);
    setIdx(0);
    setPicked(null);
    setRecords([]);
    setPhase("live");
  };

  const choose = (i: number) => {
    if (picked !== null) return;
    setPicked(i);
    const q = questions[idx];
    setRecords((r) => [...r, { question: q, chosen: i, correct: i === q.correct }]);
  };

  const next = () => {
    if (idx + 1 >= questions.length) {
      setPhase("result");
      return;
    }
    setIdx((i) => i + 1);
    setPicked(null);
  };

  const q = questions[idx];
  const answered = picked !== null;
  const score = records.filter((r) => r.correct).length;

  /* ---------------------------------------------------------------- setup */
  if (phase === "setup") {
    return (
      <div className="page-head">
        <h1>Mock Interview</h1>
        <p>
          {INTERVIEW_QUESTIONS.length} questions across {INTERVIEW_CATEGORIES.length} categories. Answers are graded
          instantly, with the explanation and the follow-up an interviewer would push with.
        </p>

        <div className="grid grid-2" style={{ marginTop: 20 }}>
          <div className="card">
            <h3>1 · Choose a category</h3>
            <div className="chips">
              <button className={`chip ${category === "All" ? "active" : ""}`} onClick={() => setCategory("All")}>
                All ({INTERVIEW_QUESTIONS.length})
              </button>
              {INTERVIEW_CATEGORIES.map((c) => {
                const n = INTERVIEW_QUESTIONS.filter((q) => q.category === c).length;
                return (
                  <button key={c} className={`chip ${category === c ? "active" : ""}`} onClick={() => setCategory(c)}>
                    {c} ({n})
                  </button>
                );
              })}
            </div>
          </div>

          <div className="card">
            <h3>2 · Number of questions</h3>
            <div className="chips">
              {[5, 8, 12, 20].map((n) => (
                <button key={n} className={`chip ${count === n ? "active" : ""}`} onClick={() => setCount(n)}>
                  {n}
                </button>
              ))}
            </div>
            <p className="hint" style={{ marginTop: 14 }}>
              The pool for this category has <b>{pool.length}</b> question{pool.length === 1 ? "" : "s"}. Questions are
              shuffled each run, so repeat the drill.
            </p>
            <button className="primary" style={{ marginTop: 8 }} onClick={start} disabled={pool.length === 0}>
              Start interview →
            </button>
          </div>
        </div>

        <div className="card" style={{ marginTop: 16 }}>
          <h3>How to use this</h3>
          <ul className="bullets">
            <li>
              <b>Say your answer out loud before clicking.</b> Reading the options first is practice for the exam, not for
              the interview.
            </li>
            <li>
              <b>The follow-up line is the real question.</b> The follow-up is where candidates are separated - be ready
              to defend your choice.
            </li>
            <li>
              <b>Score below 70% on a category? Re-read the explanations.</b> They are written as study material and
              double as a revision sheet for <code>docs/INTERVIEW_PREP.md</code>.
            </li>
            <li>
              <b>Every question maps to something real in this repo.</b> Open the cited file and check the claim - that
              is what makes it defensible in a live interview.
            </li>
          </ul>
        </div>
      </div>
    );
  }

  /* ----------------------------------------------------------------- live */
  if (phase === "live" && q) {
    const pct = Math.round((idx / questions.length) * 100);
    return (
      <div>
        <div className="page-head">
          <h1>Mock Interview</h1>
          <p>
            Question {idx + 1} of {questions.length} · score {score}/{records.length} · {q.category}
          </p>
        </div>

        <div className="progress">
          <div className="progress-fill" style={{ width: `${pct}%` }} />
        </div>

        <div className="card" style={{ marginTop: 16 }}>
          <div className="q-meta">
            <span className="badge" style={{ color: DIFF_COLOR[q.difficulty] }}>
              ● {q.difficulty}
            </span>
            <span className="badge muted">{q.category}</span>
          </div>

          <h2 className="q-text">{q.question}</h2>

          <div className="options">
            {q.options.map((opt, i) => {
              const isChosen = picked === i;
              const isRight = i === q.correct;
              let cls = "option";
              if (answered && isRight) cls += " correct";
              else if (answered && isChosen) cls += " wrong";
              else if (answered) cls += " dim";
              return (
                <button key={i} className={cls} onClick={() => choose(i)} disabled={answered}>
                  <span className="opt-key">{String.fromCharCode(65 + i)}</span>
                  <span>{opt}</span>
                </button>
              );
            })}
          </div>

          {answered && (
            <div className={`verdict ${picked === q.correct ? "good" : "bad"}`}>
              <h4>{picked === q.correct ? "✓ Correct" : "✗ Not quite"}</h4>
              <p>{q.explanation}</p>
              <p className="followup">
                <b>Interviewer follow-up:</b> {q.followUp}
              </p>
              <div className="chips" style={{ marginTop: 10 }}>
                {q.concepts.map((c) => (
                  <span key={c} className="chip tiny">
                    {c}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 18 }}>
            <span className="hint">
              {answered ? "Read the explanation, then continue." : "Pick the option you would say out loud."}
            </span>
            <button className="primary" onClick={next} disabled={!answered}>
              {idx + 1 >= questions.length ? "See result →" : "Next question →"}
            </button>
          </div>
        </div>
      </div>
    );
  }

  /* --------------------------------------------------------------- result */
  const pct = questions.length ? Math.round((score / questions.length) * 100) : 0;
  const byCat = useMemo(() => {
    const m = new Map<Category, { right: number; total: number }>();
    for (const r of records) {
      const e = m.get(r.question.category) ?? { right: 0, total: 0 };
      e.total += 1;
      if (r.correct) e.right += 1;
      m.set(r.question.category, e);
    }
    return [...m.entries()];
  }, [records]);

  const verdict =
    pct >= 85
      ? "Interview-ready on this topic. Push into the hard questions and the follow-ups."
      : pct >= 65
        ? "Solid base. Re-read the missed explanations, then repeat the same category."
        : "Work through the explanations for the missed questions and drill this category again.";

  return (
    <div>
      <div className="page-head">
        <h1>Interview Result</h1>
        <p>
          You scored {score}/{questions.length} ({pct}%).
        </p>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h3>Breakdown by category</h3>
          {byCat.map(([cat, e]) => (
            <div key={cat} className="bar-row">
              <div className="bar-label">
                <span>{cat}</span>
                <span className="mono">
                  {e.right}/{e.total}
                </span>
              </div>
              <div className="bar">
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.round((e.right / Math.max(e.total, 1)) * 100)}%`,
                    background: e.right / e.total >= 0.7 ? "var(--accent)" : "var(--warn)",
                  }}
                />
              </div>
            </div>
          ))}
          <p className="hint" style={{ marginTop: 14 }}>{verdict}</p>
          <button className="primary" onClick={() => setPhase("setup")}>
            Start another round
          </button>
        </div>

        <div className="card">
          <h3>Review</h3>
          <label className="toggle">
            <input type="checkbox" checked={showExplanations} onChange={(e) => setShowExplanations(e.target.checked)} />
            Show explanations
          </label>
          <div style={{ marginTop: 10 }}>
            {records.map((r, i) => (
              <details key={i} className="review-item" open={!showExplanations ? false : undefined}>
                <summary>
                  <span className={r.correct ? "tick good" : "tick bad"}>{r.correct ? "✓" : "✗"}</span>
                  <span className="review-q">{r.question.question}</span>
                </summary>
                {showExplanations && (
                  <div className="review-body">
                    <p className="hint">
                      You chose <b>{String.fromCharCode(65 + r.chosen)}</b>. Correct answer:{" "}
                      <b>{String.fromCharCode(65 + r.question.correct)}</b>.
                    </p>
                    <p>{r.question.explanation}</p>
                    <p className="followup">
                      <b>Follow-up:</b> {r.question.followUp}
                    </p>
                  </div>
                )}
              </details>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
