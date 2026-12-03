// Prediction engine: "follow the more accurate expert".
// Rules for one match, using only results of matches before it:
//   0. only one expert is open (the other is paid)      → his team             (kind 'solo')
//      (a forced choice: it does not count as "whom the system went with last time")
//   1. every open expert says the same team            → that team            (kind 'agree')
//   2. they differ, one expert has the best accuracy   → that expert's team   (kind 'leader')
//      accuracy = right / counted, from the very first match; an expert with no record yet ranks lowest
//   3. they differ and the best accuracies are equal   → the expert the system followed last time,
//      if he is one of them                             (kind 'stay')
//   4. otherwise (no one followed yet / no open pick)   → no prediction       (kind 'tie' / 'noopen')
// A prediction value is 0 (team 1), 1 (team 2), null (paid / hidden) or -1 (expert not tracked for that match).
// m.preds    = what was known when the match was entered (drives the prediction)
// m.revealed = paid picks that became known only later (they still count in that expert's accuracy)
(function (root) {
  'use strict';

  const KINDS = ['agree', 'solo', 'leader', 'stay', 'tie', 'noopen'];
  const CHOSEN = ['leader', 'stay']; // decisions that set "whom the system went with last time"
  const isDone = m => m.result === 0 || m.result === 1;
  const isOpen = p => p === 0 || p === 1;
  const isPaid = p => p === null;
  const norm = s => String(s || '').trim().toLowerCase();

  // Pads/truncates a match to n experts; missing experts become -1 (not tracked).
  function fit(m, n) {
    const P = m.preds || [], V = m.revealed || [];
    if (P.length === n && V.length === n) return m;
    const preds = [], revealed = [];
    for (let i = 0; i < n; i++) {
      const p = P[i];
      preds.push(isOpen(p) || isPaid(p) ? p : -1);
      revealed.push(isPaid(p) && isOpen(V[i]) ? V[i] : null);
    }
    return { ...m, preds, revealed };
  }

  function splitOf(P) {
    const v0 = P.filter(x => x === 0).length, v1 = P.filter(x => x === 1).length;
    return { key: Math.max(v0, v1) + '-' + Math.min(v0, v1), majTeam: v0 > v1 ? 0 : v1 > v0 ? 1 : null, v0, v1, k: v0 + v1, paid: P.filter(isPaid).length };
  }

  // Decision-time picks with later-revealed paid picks filled in.
  function fullPreds(m) {
    return m.preds.map((p, i) => (isOpen(p) ? p : isPaid(p) && m.revealed && isOpen(m.revealed[i]) ? m.revealed[i] : null));
  }

  // Applies an edit to a stored match. data.preds must already be in the new team order.
  function mergeEdit(old, data) {
    const swapped = norm(data.t1) === norm(old.t2) && norm(data.t2) === norm(old.t1);
    const m = { ...old, ...data };
    if (swapped && isDone(old)) m.result = 1 - old.result;
    m.revealed = data.preds.map((p, i) => (isPaid(p) && data.revealed && isOpen(data.revealed[i]) ? data.revealed[i] : null));
    return m;
  }

  function newStats(n) {
    const ex = [];
    for (let i = 0; i < n; i++) ex.push({ c: 0, n: 0, hist: [], streak: 0, paid: 0, paidRev: { c: 0, n: 0 } });
    // pair[i][j]: matches where i and j picked different teams and i was right
    const pair = Array.from({ length: n }, () => Array.from({ length: n }, () => ({ c: 0, n: 0 })));
    return { size: n, n: 0, ex, pair, leader: null };
  }

  // a/b vs c/d without rounding; an expert with no record yet ranks below everybody
  const cmpAcc = (x, y) => (x.n === 0 || y.n === 0 ? (x.n ? 1 : 0) - (y.n ? 1 : 0) : x.c * y.n - y.c * x.n);

  function decide(S, P) {
    const open = P.map((_, i) => i).filter(i => isOpen(P[i]));
    const recs = open.map(i => ({ i, team: P[i], c: S.ex[i].c, n: S.ex[i].n }));
    const base = { recs, leaderBefore: S.leader, n: S.n };
    if (!open.length) return { ...base, pick: null, kind: 'noopen', follow: null };
    if (open.length === 1) return { ...base, pick: P[open[0]], kind: 'solo', follow: open[0] };
    if (open.every(i => P[i] === P[open[0]])) return { ...base, pick: P[open[0]], kind: 'agree', follow: null };
    let best = [open[0]];
    for (const i of open.slice(1)) {
      const d = cmpAcc(S.ex[i], S.ex[best[0]]);
      if (d > 0) best = [i]; else if (d === 0) best.push(i);
    }
    if (best.length === 1) return { ...base, pick: P[best[0]], kind: 'leader', follow: best[0] };
    if (best.every(i => P[i] === P[best[0]])) return { ...base, pick: P[best[0]], kind: 'leader', follow: best[0] }; // tied experts agree
    if (S.leader !== null && best.includes(S.leader)) return { ...base, pick: P[S.leader], kind: 'stay', follow: S.leader };
    return { ...base, pick: null, kind: 'tie', follow: null };
  }

  function update(S, m) {
    const P = m.preds, F = fullPreds(m), r = m.result;
    F.forEach((p, i) => {
      const e = S.ex[i];
      if (isPaid(P[i])) e.paid++;
      if (!isOpen(p)) return;
      const ok = p === r ? 1 : 0;
      e.c += ok; e.n++; e.hist.push(ok);
      e.streak = ok ? (e.streak >= 0 ? e.streak + 1 : 1) : (e.streak <= 0 ? e.streak - 1 : -1);
      if (!isOpen(P[i])) { e.paidRev.c += ok; e.paidRev.n++; }
    });
    for (let i = 0; i < S.size; i++) for (let j = 0; j < S.size; j++) {
      if (i === j || !isOpen(F[i]) || !isOpen(F[j]) || F[i] === F[j]) continue;
      S.pair[i][j].n++; if (F[i] === r) S.pair[i][j].c++;
    }
    S.n++;
  }

  // Walk-forward over matches in learning order: every match is decided from the matches before it only.
  function run(matches, names) {
    const n = names.length, S = newStats(n), rows = [];
    for (const raw of matches) {
      const m = fit(raw, n);
      const pred = decide(S, m.preds);
      rows.push({ m, pred });
      // "who the system went with last time": for a locked match, whom it really went with when locked
      const f = raw.lockedFollow !== undefined ? raw.lockedFollow : CHOSEN.includes(pred.kind) ? pred.follow : null;
      if (f !== null && f >= 0 && f < n) S.leader = f;
      if (isDone(m)) update(S, m);
    }
    return { rows, S, size: n };
  }

  function predictWith(R, raw) { const m = fit(raw, R.size); return decide(R.S, m.preds); }

  function evaluate(rows) {
    const ev = { n: 0, sys: 0, skipped: 0, settled: 0, byKind: {}, series: [] };
    KINDS.forEach(k => { ev.byKind[k] = { c: 0, n: 0 }; });
    rows.forEach(({ m, pred }) => {
      if (!isDone(m)) return;
      ev.settled++;
      const b = ev.byKind[pred.kind] || (ev.byKind[pred.kind] = { c: 0, n: 0 });
      b.n++;
      if (pred.pick === null) { ev.skipped++; return; }
      const ok = pred.pick === m.result ? 1 : 0;
      ev.n++; ev.sys += ok; b.c += ok;
      ev.series.push(ev.sys / ev.n);
    });
    return ev;
  }

  const api = { KINDS, CHOSEN, run, decide, predictWith, evaluate, fit, splitOf, isDone, isOpen, isPaid, norm, fullPreds, mergeEdit, cmpAcc };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Engine = api;
})(this);
