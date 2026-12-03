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
    const grid = () => Array.from({ length: n }, () => Array.from({ length: n }, () => ({ c: 0, n: 0 })));
    // same[i][j]: matches where both teams are known (revealed paid picks too); c = how often they said the same team
    // paidSame[i][j]: i was paid (team revealed later) and j open; c = how often i's paid team was j's team
    // solo[j]: j was the only open expert (the rest paid); c = how often j was right then
    return { size: n, n: 0, ex, pair, leader: null, same: grid(), paidSame: grid(), solo: Array.from({ length: n }, () => ({ c: 0, n: 0 })) };
  }

  // ---- "andaza": when one expert is open and the other paid, guess the paid team and each team's chance ----
  // Display only: the pick itself always follows the rule in decide(). Uses only the matches before this one.
  const K = 3; // how many matches of evidence the fallback is worth
  const blend = (c, n, prior) => (c + K * prior) / (n + K);
  const lap = (c, n) => (c + 1) / (n + 2);
  function paidInsight(S, P) {
    const open = P.map((_, i) => i).filter(i => isOpen(P[i])), paid = P.map((_, i) => i).filter(i => isPaid(P[i]));
    if (open.length !== 1 || paid.length !== 1) return null;
    const j = open[0], i = paid[0], ps = S.paidSame[i][j], ag = S.same[i][j];
    const ei = S.ex[i], ej = S.ex[j];
    const qSame = blend(ps.c, ps.n, lap(ag.c, ag.n));                  // chance i's paid team == j's team
    const accI = blend(ei.paidRev.c, ei.paidRev.n, lap(ei.c, ei.n));   // i right when paid
    const accJ = blend(S.solo[j].c, S.solo[j].n, lap(ej.c, ej.n));     // j right when he is the only open one
    // chance that j's team wins, averaged over i's two possible hidden teams (each expert right with his rate)
    const bothSay = accI * accJ / (accI * accJ + (1 - accI) * (1 - accJ));
    const split = accJ * (1 - accI) / (accJ * (1 - accI) + (1 - accJ) * accI);
    const pTeamJ = qSame * bothSay + (1 - qSame) * split;
    return { open: j, paid: i, team: P[j], qSame, accI, accJ, pTeamJ,
      counts: { paidSame: { ...ps }, same: { ...ag }, paidRev: { ...ei.paidRev }, solo: { ...S.solo[j] } } };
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
      if (i === j || !isOpen(F[i]) || !isOpen(F[j])) continue;
      S.same[i][j].n++; if (F[i] === F[j]) S.same[i][j].c++;
      if (isPaid(P[i]) && isOpen(P[j])) { S.paidSame[i][j].n++; if (F[i] === F[j]) S.paidSame[i][j].c++; }
      if (F[i] === F[j]) continue;
      S.pair[i][j].n++; if (F[i] === r) S.pair[i][j].c++;
    }
    const open = P.map((_, i) => i).filter(i => isOpen(P[i]));
    if (open.length === 1 && P.some(isPaid)) { S.solo[open[0]].n++; if (P[open[0]] === r) S.solo[open[0]].c++; }
    S.n++;
  }

  // Walk-forward over matches in learning order: every match is decided from the matches before it only.
  function run(matches, names) {
    const n = names.length, S = newStats(n), rows = [];
    for (const raw of matches) {
      const m = fit(raw, n);
      const pred = decide(S, m.preds);
      if (pred.kind === 'solo') pred.insight = paidInsight(S, m.preds); // knowledge before this match only
      rows.push({ m, pred });
      // "who the system went with last time": for a locked match, whom it really went with when locked
      const f = raw.lockedFollow !== undefined ? raw.lockedFollow : CHOSEN.includes(pred.kind) ? pred.follow : null;
      if (f !== null && f >= 0 && f < n) S.leader = f;
      if (isDone(m)) update(S, m);
    }
    return { rows, S, size: n };
  }

  function predictWith(R, raw) {
    const m = fit(raw, R.size), pred = decide(R.S, m.preds);
    if (pred.kind === 'solo') pred.insight = paidInsight(R.S, m.preds);
    return pred;
  }

  function evaluate(rows) {
    const ev = { n: 0, sys: 0, skipped: 0, settled: 0, byKind: {}, series: [],
      // andaza check on settled one-paid matches: did its team win? did it guess the paid team right?
      andaza: { n: 0, c: 0, open: 0, guessN: 0, guessC: 0 } };
    KINDS.forEach(k => { ev.byKind[k] = { c: 0, n: 0 }; });
    rows.forEach(({ m, pred }) => {
      const ins = pred.insight;
      if (ins && pred.kind === 'solo') {
        const rv = m.revealed && m.revealed[ins.paid];
        if (isOpen(rv)) { ev.andaza.guessN++; if ((ins.qSame >= 0.5) === (rv === ins.team)) ev.andaza.guessC++; }
        if (isDone(m)) {
          const team = ins.pTeamJ >= 0.5 ? ins.team : 1 - ins.team;
          ev.andaza.n++; if (team === m.result) ev.andaza.c++; if (ins.team === m.result) ev.andaza.open++;
        }
      }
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

  const api = { KINDS, CHOSEN, run, decide, paidInsight, predictWith, evaluate, fit, splitOf, isDone, isOpen, isPaid, norm, fullPreds, mergeEdit, cmpAcc };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Engine = api;
})(this);
