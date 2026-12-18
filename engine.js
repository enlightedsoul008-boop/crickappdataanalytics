// Prediction engine: learns from completed matches and combines several
// "mini models" whose weights adapt to how well each one has actually performed.
// Works for any number of experts (the app uses 10).
// A prediction value is 0 (team 1), 1 (team 2), null (paid / hidden) or -1 (expert not tracked for that match).
// m.preds    = what was known when the match was entered (drives the prediction + situation stats)
// m.revealed = paid picks that became known only later (used only to learn expert records)
(function (root) {
  'use strict';

  // Tunables (benchmarked; see run(matches, names, opts) to override for experiments).
  const DEFAULTS = {
    eta: 0.35,    // learning rate for model weights (higher = faster shift to winners)
    share: 0.02,  // keeps every model alive so the mix can re-adapt when patterns change
    calLr: 0.05,  // online confidence calibration speed
    damp: 0.6,    // how much one expert's vote counts in the vote-combining models
    prior: 4,     // pseudo-matches pulling a new expert's accuracy toward 50%
    decay: 1,     // per-match fade of old results in expert accuracy (1 = never fade)
    shrink: 0,    // confidence held back while little is known: × n / (n + shrink)
    lrRate: 0.1,  // learning speed of the learned-weights model (0 = model switched off)
    lrL2: 0.02,   // keeps learned weights small until there is evidence
  };
  const CAL_MIN = 0.3, CAL_MAX = 3;
  let cfg = DEFAULTS;

  const MODELS = [
    { id: 'maj',  name: 'Simple Majority' },
    { id: 'acc',  name: 'Expert Accuracy' },
    { id: 'role', name: 'Majority / Minority Role' },
    { id: 'pat',  name: 'Pattern / Group Memory' },
    { id: 'form', name: 'Recent Form' },
    { id: 'team', name: 'Team-specific' },
    { id: 'h2h',  name: 'Head-to-Head' },
    { id: 'lrn',  name: 'Learned Weights' },
    { id: 'side', name: 'Side Group Memory' },
    { id: 'load', name: 'Load (majority kitni bhaari)' },
  ];

  // ⚖️ Load: what share of the open experts stand on the majority side. The Load model LEARNS how often the
  // majority has won at each load level (it can learn "at 80%+ load the minority usually wins" as well as the
  // opposite). Benchmarked (5 kinds of seasons × 20 × 1000 matches, 13 experts): +0.3% on average, at most −0.07%
  // where load means nothing. A fixed extra priority (×2 / ×3 / ×5 start weight) gained nothing more, so its weight
  // grows only as it proves itself, like every other model.
  const LOAD_BUCKETS = [
    { id: 'A', lab: '80%+', min: 0.8 },
    { id: 'B', lab: '70–80%', min: 0.7 },
    { id: 'C', lab: '60–70%', min: 0.6 },
    { id: 'D', lab: '50–60%', min: 0 },
  ];
  // null: a tie, or fewer than 3 open experts (too few for a load to mean anything)
  function loadOf(P) {
    const sp = splitOf(P);
    if (sp.majTeam === null || sp.k < 3) return null;
    const share = Math.max(sp.v0, sp.v1) / sp.k;
    return { share, majTeam: sp.majTeam, bucket: LOAD_BUCKETS.find(b => share >= b.min - 1e-9) };
  }

  const BUCKETS = [
    { lab: 'STRONG', min: 0.72 },
    { lab: 'GOOD',   min: 0.62 },
    { lab: 'LEAN',   min: 0.55 },
    { lab: 'RISKY',  min: 0 },
  ];

  const cnt = () => ({ c: 0, n: 0 });
  const get = (o, k) => o[k] || (o[k] = cnt());
  const rate = (c, n, prior = 0.5, k = 2) => (c + prior * k) / (n + k);
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const logit = p => Math.log(p / (1 - p));
  const sig = z => 1 / (1 + Math.exp(-z));
  const norm = s => String(s || '').trim().toLowerCase();
  const isDone = m => m.result === 0 || m.result === 1;
  const isOpen = p => p === 0 || p === 1;
  const isPaid = p => p === null;
  // A stable key for expert i of match m, used only to break exact ties: the page passes each expert's permanent id
  // in m.keys, so re-ordering the experts on screen never changes a pick or a star. Without keys: the position.
  const keyOf = (m, i) => (m.keys && m.keys[i] !== undefined ? String(m.keys[i]) : String(i).padStart(6, '0'));
  const pc = x => Math.round(x * 100) + '%';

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

  // Role of an open expert among the open votes.
  // key = exact situation ("3/4" = agrees with 2 others out of 4 open), cat = broad bucket.
  function roleOf(P, i) {
    const k = P.filter(isOpen).length, agree = P.filter(x => x === P[i]).length;
    const cat = k === 1 ? 'solo' : agree * 2 > k ? 'maj' : agree * 2 < k ? 'min' : 'tie';
    return { key: agree + '/' + k, cat, agree, k };
  }

  function splitOf(P) {
    const v0 = P.filter(x => x === 0).length, v1 = P.filter(x => x === 1).length;
    return {
      key: Math.max(v0, v1) + '-' + Math.min(v0, v1),
      majTeam: v0 > v1 ? 0 : v1 > v0 ? 1 : null,
      v0, v1, k: v0 + v1, paid: P.filter(isPaid).length,
    };
  }

  // Split keys ordered: more open votes first, then more one-sided first.
  function splitSort(keys) {
    const parse = k => k.split('-').map(Number);
    return keys.slice().sort((x, y) => {
      const [a1, b1] = parse(x), [a2, b2] = parse(y);
      return (a2 + b2) - (a1 + b1) || (a2 - b2) - (a1 - b1);
    });
  }

  // Grouping of experts, normalised so the first open expert is always on side "0"; "x" = not open.
  function patternKey(P) {
    const f = P.find(isOpen);
    return P.map(x => (isOpen(x) ? String(x ^ f) : 'x')).join('');
  }

  function patternSides(key, names) {
    const a = [], b = [], off = [];
    key.split('').forEach((ch, i) => (ch === '0' ? a : ch === '1' ? b : off).push(names[i]));
    return { a, b, off };
  }

  function patternLabel(key, names) {
    const { a, b } = patternSides(key, names);
    return b.length ? a.join('+') + ' vs ' + b.join('+') : a.join('+') + (a.length > 1 ? ' (sab same)' : ' (akela open)');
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

  const grid = n => Array.from({ length: n }, () => Array.from({ length: n }, cnt));

  function newStats(n) {
    const ex = [];
    for (let i = 0; i < n; i++) ex.push({ c: 0, n: 0, dc: 0, dn: 0, paid: 0, paidRev: cnt(), hist: [], streak: 0, teams: {}, role: {}, cat: {} });
    // pair[i][j]: i right when i and j disagreed; agree[i][j]: both right when they agreed
    // lw: one learned weight per expert (online logistic regression on the votes)
    // sides[key]: the exact group of open experts that stood on one side (key = their indices), how often that side
    // won, overall and separately when the group was the majority / the minority / a tie
    return { size: n, n: 0, ex, pair: grid(n), agree: grid(n), split: {}, pattern: {}, lw: Array(n).fill(0), sides: {}, load: {} };
  }

  const sideKey = idx => idx.slice().sort((a, b) => a - b).join(',');
  // the two sides of a match: open experts only (paid picks are not part of the decision-time situation)
  function sidesOf(P) {
    const sp = splitOf(P);
    return [0, 1].map(team => {
      const idx = P.map((p, i) => (p === team ? i : -1)).filter(i => i >= 0);
      return { team, idx, key: sideKey(idx), role: sp.majTeam === null ? 'tie' : sp.majTeam === team ? 'maj' : 'min' };
    });
  }

  function update(S, m) {
    const P = m.preds, F = fullPreds(m), r = m.result, n = S.size;
    F.forEach((p, i) => {
      const e = S.ex[i];
      if (isPaid(P[i])) e.paid++;
      if (!isOpen(p)) return;
      const ok = p === r ? 1 : 0;
      e.c += ok; e.n++;
      e.dc = e.dc * cfg.decay + ok; e.dn = e.dn * cfg.decay + 1;
      e.hist.push(ok);
      e.streak = ok ? (e.streak >= 0 ? e.streak + 1 : 1) : (e.streak <= 0 ? e.streak - 1 : -1);
      [norm(m.t1), norm(m.t2)].forEach(t => { const tc = get(e.teams, t); tc.c += ok; tc.n++; });
      if (!isOpen(P[i])) { e.paidRev.c += ok; e.paidRev.n++; return; }
      // role records describe the situation that was visible at decision time
      const ro = roleOf(P, i);
      const a = get(e.role, ro.key); a.c += ok; a.n++;
      const b = get(e.cat, ro.cat); b.c += ok; b.n++;
    });
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      if (i === j || !isOpen(F[i]) || !isOpen(F[j])) continue;
      const cell = F[i] !== F[j] ? S.pair[i][j] : S.agree[i][j];
      cell.n++; if (F[i] === r) cell.c++;
    }
    const sp = splitOf(P), s = get(S.split, sp.key);
    s.n++; if (sp.majTeam !== null && sp.majTeam === r) s.c++;
    const pt = get(S.pattern, patternKey(P));
    pt.n++; if (P.find(isOpen) === r) pt.c++;
    sidesOf(P).forEach(sd => {
      if (!sd.idx.length) return;
      const g = S.sides[sd.key] || (S.sides[sd.key] = { c: 0, n: 0, maj: cnt(), min: cnt(), tie: cnt() });
      const won = sd.team === r ? 1 : 0;
      g.n++; g.c += won; g[sd.role].n++; g[sd.role].c += won;
    });
    const ld = loadOf(P);
    if (ld) { const g = get(S.load, ld.bucket.id); g.n++; if (ld.majTeam === r) g.c++; }
    // learned weights: one gradient step on this match. Experts who move together share the credit,
    // instead of each being counted in full as the vote-combining models do.
    if (cfg.lrRate > 0) {
      const x = F.map(p => (p === 0 ? 1 : p === 1 ? -1 : 0));
      const z = x.reduce((a, v, i) => a + v * S.lw[i], 0), err = (r === 0 ? 1 : 0) - sig(z);
      x.forEach((v, i) => { if (v) S.lw[i] += cfg.lrRate * (err * v - cfg.lrL2 * S.lw[i]); });
    }
    S.n++;
  }

  // Naive-Bayes style vote: each open expert pushes toward their pick by log-odds of their accuracy.
  // Damped because experts are rarely fully independent; final calibration fixes the rest.
  function nb(P, accs, damp) {
    let z = 0;
    P.forEach((p, i) => { if (isOpen(p)) z += (p === 0 ? 1 : -1) * logit(clamp(accs[i], 0.1, 0.9)); });
    return sig(z * damp);
  }

  // Every model returns P(team 1 wins).
  function modelProbs(S, m) {
    const P = m.preds, out = {}, n = S.size;
    const sp = splitOf(P);
    const overall = S.ex.map(e => rate(e.dc, e.dn, 0.5, cfg.prior));
    const damp = cfg.damp;

    out.maj = clamp(0.5 + 0.3 * (sp.v0 - sp.v1) / n, 0.05, 0.95);

    out.acc = nb(P, overall, damp);

    // exact situation record, backed off to the broad role bucket, backed off to overall accuracy
    out.role = nb(P, S.ex.map((e, i) => {
      if (!isOpen(P[i])) return 0.5;
      const ro = roleOf(P, i), c = e.cat[ro.cat] || cnt(), r = e.role[ro.key] || cnt();
      return rate(r.c, r.n, rate(c.c, c.n, overall[i], 3), 3);
    }), damp);

    // Group memory: how often each agreeing pair was right together; the exact grouping's own
    // history (when it has repeated) refines that.
    let za = 0, ka = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      if (!isOpen(P[i]) || P[i] !== P[j]) continue;
      const g = S.agree[i][j];
      za += (P[i] === 0 ? 1 : -1) * logit(clamp(rate(g.c, g.n, (overall[i] + overall[j]) / 2, 3), 0.1, 0.9));
      ka++;
    }
    const group = ka ? sig((za / ka) * 1.5) : out.acc;
    const first = P.find(isOpen);
    const pt = S.pattern[patternKey(P)] || cnt();
    const side0 = rate(pt.c, pt.n, first === 0 ? group : 1 - group, 3);
    out.pat = first === 0 ? side0 : 1 - side0;

    out.form = nb(P, S.ex.map((e, i) => {
      const h = e.hist.slice(-8);
      return rate(h.reduce((a, b) => a + b, 0), h.length, overall[i], 2);
    }), damp);

    const t1 = norm(m.t1), t2 = norm(m.t2);
    out.team = nb(P, S.ex.map((e, i) => {
      const a = e.teams[t1] || cnt(), b = e.teams[t2] || cnt();
      return rate(a.c + b.c, a.n + b.n, overall[i], 3);
    }), damp);

    let z = 0, k = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      if (!isOpen(P[i]) || !isOpen(P[j]) || P[i] === P[j]) continue;
      const pr = S.pair[i][j];
      z += (P[i] === 0 ? 1 : -1) * logit(clamp(rate(pr.c, pr.n, 0.5, 2), 0.1, 0.9));
      k++;
    }
    out.h2h = k ? sig((z / k) * 1.5) : out.maj;

    out.lrn = clamp(sig(P.reduce((a, p, i) => a + (p === 0 ? 1 : p === 1 ? -1 : 0) * S.lw[i], 0)), 0.02, 0.98);

    // Side Group Memory: how often each side's exact group won before; neutral (0.5) for a group never seen
    const sideRate = sd => { if (!sd.idx.length) return 0.5; const g = S.sides[sd.key]; return g ? rate(g.c, g.n, 0.5, 4) : 0.5; };
    const [s0, s1] = sidesOf(P).map(sideRate);
    out.side = sig((logit(clamp(s0, 0.05, 0.95)) - logit(clamp(s1, 0.05, 0.95))) / 2);

    // Load: how often the majority won before at this load level; neutral (0.5) for a tie / under 3 open experts
    const ld = loadOf(P);
    if (!ld) out.load = 0.5;
    else { const g = S.load[ld.bucket.id] || cnt(), pm = clamp(rate(g.c, g.n, 0.5, 4), 0.05, 0.95); out.load = ld.majTeam === 0 ? pm : 1 - pm; }

    return out;
  }

  function weightsFrom(lw) {
    const ids = Object.keys(lw), mx = Math.max(...ids.map(k => lw[k]));
    const w = {}; let s = 0;
    ids.forEach(k => { w[k] = Math.exp(lw[k] - mx); s += w[k]; });
    ids.forEach(k => { w[k] /= s; });
    return w;
  }

  const mix = (probs, w) => MODELS.reduce((p, md) => p + w[md.id] * probs[md.id], 0);
  // Scales confidence (never flips the pick): cal > 1 sharpens, < 1 softens.
  const calibrate = (pRaw, cal) => sig(cal * logit(clamp(pRaw, 1e-4, 1 - 1e-4)));

  function finalize(pRaw, cal, probs, w, m, S) {
    let pick;
    if (Math.abs(pRaw - 0.5) > 1e-9) pick = pRaw > 0.5 ? 0 : 1;
    else {
      const sp = splitOf(m.preds);
      if (sp.majTeam !== null) pick = sp.majTeam;
      else {
        let best = -1;
        S.ex.forEach((e, i) => {
          if (!isOpen(m.preds[i])) return;
          const d = best < 0 ? 1 : rate(e.c, e.n) - rate(S.ex[best].c, S.ex[best].n);
          if (d > 0 || (d === 0 && keyOf(m, i) < keyOf(m, best))) best = i;
        });
        pick = m.preds[best];
      }
    }
    const pCal = calibrate(pRaw, cal);
    // with little history, hold confidence back (the pick itself never changes)
    const p = cfg.shrink > 0 ? 0.5 + (pCal - 0.5) * (S.n / (S.n + cfg.shrink)) : pCal;
    const conf = Math.max(p, 1 - p);
    const verdict = BUCKETS.find(b => conf >= b.min).lab;
    return { p, pCal, pRaw, pick, conf, verdict, probs, w: { ...w }, n: S.n };
  }

  function insights(S, m, names, pick) {
    const P = m.preds, out = [], tn = [m.t1, m.t2];
    const recOf = r => (r && r.n ? `${r.c}/${r.n} sahi (${pc(r.c / r.n)})` : 'abhi tak koi record nahi');

    const sp = splitOf(P);
    const paidNames = names.filter((_, i) => isPaid(P[i]));
    if (paidNames.length) out.push(`💰 Paid: ${paidNames.join(', ')} — system sirf ${sp.k} open prediction se decide kar raha hai.`);

    if (sp.k === 1) {
      const i = P.findIndex(isOpen), e = S.ex[i];
      out.push(`Sirf ${names[i]} open hai (${tn[P[i]]}). Overall: ${recOf(e)}. Akela open hone pe: ${recOf(e.cat.solo)}.`);
      if (pick !== undefined && pick !== P[i]) out.push(`⚠️ System ${names[i]} ke OPPOSITE ja raha hai, kyunki uska record 50% se kam hai.`);
    } else if (sp.majTeam !== null) {
      const s = S.split[sp.key];
      out.push(`${sp.key} split (majority: ${tn[sp.majTeam]}) — pehle ${s && s.n ? `majority ${s.c}/${s.n} baar jeeti (${pc(s.c / s.n)})` : 'is split ka koi data nahi'}.`);
      const ld = loadOf(P);
      if (ld) {
        const g = S.load[ld.bucket.id];
        out.push(`⚖️ Load ${pc(ld.share)} ${tn[ld.majTeam]} pe (${ld.bucket.lab} wala load) — ${g && g.n
          ? `aise load pe pehle majority ${g.c}/${g.n} jeeti, minority ${g.n - g.c}/${g.n}${g.n >= 5 && g.c / g.n < 0.45 ? ' ⚠️ yahan minority zyada jeetti hai' : ''}`
          : 'aise load ka abhi koi record nahi'}.`);
      }
    } else {
      out.push(`${sp.key} split — majority nahi hai, system experts ki history se decide karega.`);
    }

    const key = patternKey(P), pt = S.pattern[key];
    if (sp.k > 1 && pt && pt.n) {
      const f = P.find(isOpen);
      const side0 = names.filter((_, i) => P[i] === f).join('+');
      out.push(`Ye exact grouping pehle ${pt.n} baar aayi — ${side0} side ${pt.c}/${pt.n} baar sahi (${pc(pt.c / pt.n)}).`);
    }

    // strongest agreeing pair with enough history
    let bestPair = null;
    for (let i = 0; i < P.length; i++) for (let j = i + 1; j < P.length; j++) {
      if (!isOpen(P[i]) || P[i] !== P[j]) continue;
      const g = S.agree[i][j];
      if (g.n >= 5 && (!bestPair || g.c / g.n > bestPair.r)) bestPair = { i, j, r: g.c / g.n, g };
    }
    if (bestPair) out.push(`${names[bestPair.i]} + ${names[bestPair.j]} (${tn[P[bestPair.i]]}) — jab ye dono saath hote hain: ${recOf(bestPair.g)}.`);

    P.forEach((p, i) => {
      if (!isOpen(p)) return;
      const e = S.ex[i], ro = roleOf(P, i);
      if (ro.cat === 'min' && ro.agree === 1) out.push(`${names[i]} akela opposite (${tn[p]}) — minority me hote hue ${recOf(e.cat.min)}.`);
      if (e.streak >= 3) out.push(`🔥 ${names[i]} lagatar ${e.streak} match se sahi.`);
      if (e.streak <= -3) out.push(`❄️ ${names[i]} lagatar ${-e.streak} match se galat.`);
    });

    // each side's exact group: how it did before when it stood together on one side
    if (sp.k > 1) sidesOf(P).forEach(sd => {
      if (!sd.idx.length) return;
      const g = S.sides[sd.key], who = sd.idx.map(i => names[i]).join(' + ');
      out.push(g && g.n ? `👥 ${who} (${tn[sd.team]}) — pehle ${g.n} baar ek taraf: ${g.c} WIN, ${g.n - g.c} LOSS.`
        : `👥 ${who} (${tn[sd.team]}) — ye group pehli baar ek taraf hai.`);
    });

    if (S.n >= 5 && sp.k > 1) {
      // smoothed rate so 1/1 does not outrank 30/45; ties → more matches
      const sc = e => (e.c + 1) / (e.n + 2);
      let best = -1;
      S.ex.forEach((e, i) => {
        if (!isOpen(P[i]) || !e.n) return;
        const b = S.ex[best];
        if (best < 0 || sc(e) > sc(b) || (sc(e) === sc(b) && e.n > b.n)) best = i;
      });
      if (best >= 0) out.push(`Open experts me best: ${names[best]} (${pc(S.ex[best].c / S.ex[best].n)}, ${S.ex[best].c}/${S.ex[best].n}) ne ${tn[P[best]]} bola.`);
    }
    return out;
  }

  // Walk-forward: every match is predicted using ONLY the matches before it,
  // so the accuracy shown for past matches is honest, not hindsight.
  // fairIds (optional): matches to ALSO predict "fairly", i.e. from the matches of EARLIER DAYS only. They are
  // predicted the moment the walk reaches their date, before any match of that date is learned from, which is
  // exactly run(matches dated before d) + predictWith, but in a single pass. Matches must be in date order.
  function run(matches, names, opts, fairIds) {
    cfg = opts ? { ...DEFAULTS, ...opts } : DEFAULTS;
    const n = names.length, S = newStats(n), lw = {};
    let cal = 1;
    MODELS.forEach(md => { lw[md.id] = 0; });
    const rows = [], fair = new Map(), byDate = new Map();
    if (fairIds) matches.forEach(raw => { if (fairIds.has(raw.id)) { if (!byDate.has(raw.date)) byDate.set(raw.date, []); byDate.get(raw.date).push(raw); } });
    let day;
    for (const raw of matches) {
      if (fairIds && raw.date !== day) {
        day = raw.date;
        (byDate.get(day) || []).forEach(f => {
          const fm = fit(f, n);
          if (!fm.preds.some(isOpen)) return;
          const probs = modelProbs(S, fm), w = weightsFrom(lw), pred = finalize(mix(probs, w), cal, probs, w, fm, S);
          pred.insights = insights(S, fm, names, pred.pick);
          addChances(pred, S, fm);
          fair.set(f.id, pred);
        });
      }
      const m = fit(raw, n);
      if (!m.preds.some(isOpen)) continue; // nothing to predict from
      const probs = modelProbs(S, m), w = weightsFrom(lw);
      const pred = finalize(mix(probs, w), cal, probs, w, m, S);
      pred.insights = insights(S, m, names, pred.pick);
      addChances(pred, S, m);
      rows.push({ m, pred });
      if (isDone(m)) {
        MODELS.forEach(md => {
          const pa = m.result === 0 ? probs[md.id] : 1 - probs[md.id];
          lw[md.id] += cfg.eta * Math.log(clamp(pa, 0.02, 0.98));
        });
        const nw = weightsFrom(lw);
        MODELS.forEach(md => { lw[md.id] = Math.log((1 - cfg.share) * nw[md.id] + cfg.share / MODELS.length); });
        const y = m.result === 0 ? 1 : 0;
        cal = clamp(cal - cfg.calLr * (pred.pCal - y) * logit(clamp(pred.pRaw, 1e-4, 1 - 1e-4)), CAL_MIN, CAL_MAX);
        update(S, m);
      }
    }
    return { rows, S, w: weightsFrom(lw), cal, size: n, cfg, fair };
  }

  function predictWith(R, raw, names) {
    cfg = R.cfg || DEFAULTS;
    const m = fit(raw, R.size);
    const probs = modelProbs(R.S, m);
    const pred = finalize(mix(probs, R.w), R.cal, probs, R.w, m, R.S);
    pred.insights = insights(R.S, m, names, pred.pick);
    addChances(pred, R.S, m);
    return pred;
  }

  // ---- ⭐ Star expert: each open expert's own chance of being right in THIS match ----
  // score = his overall record
  //       + his OWN edge in the role he has in this match (majority / minority / tie / alone), i.e. how much better
  //         or worse than everybody else in that same role he has been (so "the majority is usually right" does not
  //         lift every majority expert; only a real personal edge counts)
  //       + half of his recent-form edge (last 8 matches against his overall record)
  // Every record is shrunk (k 4 / 12 / 16) so a few lucky matches never outrank a long good record. Only matches
  // before this one are used (S is the state before the match).
  // Benchmarked on 4 × 10 000 synthetic 11-expert matches, sparse and dense, with and without a role effect: best
  // or equal-best everywhere (the earlier exact-split + team version split the data too thin).
  // The score RANKS experts; as a probability it runs high for the top one (the best of many estimates), so the
  // page shows the star's real track record instead of this number as "his chance".
  const shr = (c, n, prior, k) => (c + prior * k) / (n + k);
  const lgt = p => Math.log(p / (1 - p)), cl95 = p => clamp(p, 0.05, 0.95);
  function expertChance(S, P, i, m) {
    const e = S.ex[i], ov = shr(e.c, e.n, 0.5, 4), ro = roleOf(P, i);
    let pc = 0, pn = 0;
    S.ex.forEach(x => { const r = x.cat[ro.cat]; if (r) { pc += r.c; pn += r.n; } });
    const pool = shr(pc, pn, 0.5, 4), c = e.cat[ro.cat] || cnt(), role = shr(c.c, c.n, pool, 12);
    const h = e.hist.slice(-8), form = shr(h.reduce((a, b) => a + b, 0), h.length, ov, 16);
    const roleEdge = lgt(cl95(role)) - lgt(cl95(pool)), formEdge = lgt(cl95(form)) - lgt(cl95(ov));
    const p = sig(lgt(cl95(ov)) + roleEdge + 0.5 * formEdge);
    return { i, p, n: e.n, parts: { overall: ov, role: ro.cat, roleRec: { c: c.c, n: c.n }, roleAll: pool, form, roleEdge, formEdge } };
  }
  function addChances(pred, S, m) {
    const P = m.preds;
    pred.chances = P.map((_, i) => i).filter(i => isOpen(P[i])).map(i => expertChance(S, P, i, m))
      .sort((a, b) => b.p - a.p || b.n - a.n || (keyOf(m, a.i) < keyOf(m, b.i) ? -1 : keyOf(m, a.i) > keyOf(m, b.i) ? 1 : 0));
    const top = pred.chances[0];
    pred.star = top ? { i: top.i, pick: P[top.i], p: top.p } : null;
    pred.sniper = isSniper(pred.conf, pred.pick, pred.star && pred.star.pick, P.filter(isOpen).length);
  }

  // 🎯 Sniper: only the surest matches. The system is confident (65%+), the ⭐ star backs the same team, and at
  // least 6 experts gave a prediction. Benchmarked (5 × 1000 synthetic matches, 3 kinds of experts): ~69–75% right
  // on 3–16% of matches vs 58–64% on all. A "load 80%+" rule was tested and left out: with experts who copy tips it
  // lowered accuracy.
  const SNIPER = { conf: 0.65, open: 6 };
  const isSniper = (conf, pick, starPick, open) => conf >= SNIPER.conf && isOpen(pick) && starPick === pick && open >= SNIPER.open;
  // why a match is not a sniper pick (first failed condition), for the page
  function sniperWhyNot(conf, pick, starPick, open) {
    if (open < SNIPER.open) return { code: 'open', open };
    if (!(conf >= SNIPER.conf)) return { code: 'conf', conf };
    if (starPick !== pick) return { code: 'star' };
    return null;
  }

  function evaluate(rows) {
    const ev = {
      n: 0, sys: 0, decisive: 0, majC: 0, sysOnDecisive: 0,
      bySplit: {}, models: {}, buckets: BUCKETS.map(b => ({ ...b, c: 0, n: 0 })), series: [], star: cnt(), sniper: cnt(),
    };
    MODELS.forEach(md => { ev.models[md.id] = cnt(); });
    let cumM = 0;
    rows.forEach(({ m, pred }) => {
      if (!isDone(m)) return;
      const ok = pred.pick === m.result ? 1 : 0;
      ev.n++; ev.sys += ok;
      const sp = splitOf(m.preds), bs = get(ev.bySplit, sp.key);
      bs.n++; bs.c += ok;
      if (sp.majTeam !== null) {
        ev.decisive++; ev.sysOnDecisive += ok;
        if (sp.majTeam === m.result) ev.majC++;
      }
      cumM += sp.majTeam === null ? 0.5 : sp.majTeam === m.result ? 1 : 0;
      ev.series.push({ s: ev.sys / ev.n, m: cumM / ev.n });
      MODELS.forEach(md => {
        const p = pred.probs[md.id], mc = ev.models[md.id];
        mc.n++;
        mc.c += Math.abs(p - 0.5) < 1e-9 ? 0.5 : ((p > 0.5 ? 0 : 1) === m.result ? 1 : 0);
      });
      const b = ev.buckets.find(x => x.lab === pred.verdict);
      b.n++; b.c += ok;
      if (pred.star && isOpen(pred.star.pick)) { ev.star.n++; if (pred.star.pick === m.result) ev.star.c++; }
      if (pred.sniper === true) { ev.sniper.n++; ev.sniper.c += ok; }
    });
    return ev;
  }

  const api = { MODELS, BUCKETS, run, predictWith, evaluate, roleOf, splitOf, splitSort, fit,
                patternKey, patternLabel, patternSides, isDone, isOpen, isPaid, norm, fullPreds, mergeEdit, sideKey, sidesOf, expertChance, SNIPER, isSniper, sniperWhyNot, LOAD_BUCKETS, loadOf };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Engine = api;
})(this);
