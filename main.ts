// Undervisited Radar challenger: convex 8-weight breakout forecaster.
//
// Reads every /input/<id>.in snapshot and writes /output/<id>.out with
// {"ranked": [...]}. A game is a breakout candidate when its visits are
// under 25,000 and its 30-day projection under exponential continuation of
// its shrunk log-slope clears the 100,000 bar. A 2-D regime gate
// (platformSlope, topP) empties the list on dead weeks, and a universal
// spike filter drops single-day explosions and collapsed peaks.
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";

const WEIGHTS = [-2.461, 0.3572, 0.7842, 0.6359, 0.4637, 0.5414, 2.3256, -0.3194];
const ELIGIBLE_VISITS = 25000;
const BREAKOUT_BAR = 100000;
const QUIET_BAR = 0.3;
const NORMAL_BAR = 0.3;
const VIRAL_BAR = 0.02;
const SMALL_BAR = 0.25;
const MAX_PICKS = 10;

const finiteNumber = (value) => typeof value === "number" && Number.isFinite(value);
const clampNumber = (value, low, high) => Math.max(low, Math.min(high, value));
const sigmoidOf = (z) => 1 / (1 + Math.exp(-clampNumber(z, -30, 30)));

const medianOf = (values) => {
  const ordered = values.slice().sort((a, b) => a - b);
  const middle = Math.floor(ordered.length / 2);
  const medianValue = ordered.length % 2 === 1 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2;
  return medianValue;
};

const olsSlopeOf = (series) => {
  const count = series.length;
  const meanX = (count - 1) / 2;
  let meanY = 0;
  for (const point of series) meanY += point;
  meanY /= count;
  let sxx = 0;
  let sxy = 0;
  for (let idx = 0; idx < count; idx += 1) {
    sxx += (idx - meanX) * (idx - meanX);
    sxy += (idx - meanX) * (series[idx] - meanY);
  }
  const slopeValue = sxx === 0 ? 0 : sxy / sxx;
  return slopeValue;
};

const logSlopeOf = (daily, age) => {
  const windowLen = Math.min(age, daily.length);
  const windowStart = daily.length - windowLen;
  const windowLogs = [];
  for (let idx = windowStart; idx < daily.length; idx += 1) windowLogs.push(Math.log(daily[idx] + 1));
  const rawSlope = olsSlopeOf(windowLogs);
  const m = windowLogs.length;
  const varF = (m * (m * m - 1)) / 12;
  const shrink = varF / (varF + 40);
  const shrunkSlope = rawSlope * shrink;
  return shrunkSlope;
};

const spikeDiscardOf = (daily) => {
  let spiky = false;
  for (let idx = 1; idx < daily.length; idx += 1) {
    const prevDay = daily[idx - 1];
    const ratioSpike = prevDay > 0 && (daily[idx] + 10) / (prevDay + 10) >= 3.5;
    if (ratioSpike) spiky = true;
  }
  let peak = 0;
  let total = 1;
  for (const day of daily) {
    total += day;
    if (day > peak) peak = day;
  }
  const lastDay = daily.length > 0 ? daily[daily.length - 1] : 0;
  const collapsedPeak = peak > 0 && peak / total > 0.35 && lastDay / peak < 0.55;
  const discard = spiky || collapsedPeak;
  return discard;
};

const firstActiveOf = (daily) => {
  let firstActive = 0;
  for (const day of daily) {
    if (firstActive === 0 && day > 0) firstActive = day;
  }
  return firstActive;
};

const featureVectorOf = (game) => {
  const daily = game.daily_visits;
  const visits = game.visits;
  const age = finiteNumber(game.days_since_release) ? game.days_since_release : 14;
  const logSlope = logSlopeOf(daily, age);
  const favorites = finiteNumber(game.favorites) ? game.favorites : 0;
  const favRatio = visits > 0 ? favorites / visits : 0;
  const favSat = Math.min(favRatio, 0.085) / 0.085;
  const session = finiteNumber(game.avg_session_min) ? game.avg_session_min : 0;
  const sessSat = Math.min(session, 20) / 20;
  const tail = daily.slice(-3);
  let tailMean = 0;
  for (const day of tail) tailMean += day;
  tailMean /= tail.length;
  const logPace = Math.log(tailMean + 1) / Math.log(25001);
  const youngFlag = age < 7 ? 1 : 0;
  const growth = logSlope;
  let projected30 = tailMean * 30;
  if (growth > 0.001) {
    const expGrowth = Math.exp(growth);
    projected30 = tailMean * expGrowth * ((Math.exp(30 * growth) - 1) / (expGrowth - 1));
  }
  const projectedTotal = visits + projected30;
  const levelDrift = clampNumber(Math.log(Math.max(projectedTotal, 1) / BREAKOUT_BAR), -3, 3) / 3;
  const hotFlag = age < 7 && firstActiveOf(daily) > 1500 ? 1 : 0;
  const vector = [1, logSlope, favSat, sessSat, logPace, youngFlag, levelDrift, hotFlag];
  return vector;
};

const breakoutChanceOf = (game) => {
  const vector = featureVectorOf(game);
  let dot = 0;
  for (let idx = 0; idx < WEIGHTS.length; idx += 1) dot += WEIGHTS[idx] * vector[idx];
  const chance = sigmoidOf(dot);
  return chance;
};

const matureSlopeOf = (game) => {
  const daily = game.daily_visits;
  const logs = [];
  for (const day of daily) logs.push(Math.log(day + 1));
  const slopeValue = olsSlopeOf(logs);
  return slopeValue;
};

const rankedPicksOf = (snapshot) => {
  const games = Array.isArray(snapshot.games) ? snapshot.games : [];
  const scored = [];
  const matureSlopes = [];
  const activeSlopes = [];
  for (const game of games) {
    const daily = game.daily_visits;
    const dailyOk = Array.isArray(daily) && daily.length > 0;
    if (dailyOk) {
      const allFinite = daily.every((day) => finiteNumber(day) && day >= 0);
      if (allFinite) {
        const age = finiteNumber(game.days_since_release) ? game.days_since_release : 14;
        const matureGame = age >= 14 && daily.length === 14 && daily.every((day) => day > 0);
        if (matureGame) matureSlopes.push(matureSlopeOf(game));
        const activeWindow = daily.slice(-Math.min(age, daily.length));
        const activeLogs = activeWindow.map((day) => Math.log(day + 1));
        if (activeLogs.length > 0) activeSlopes.push(olsSlopeOf(activeLogs));
        const visitsOk = finiteNumber(game.visits);
        const eligibleGame = visitsOk && game.visits > 0 && game.visits < ELIGIBLE_VISITS;
        if (eligibleGame) {
          const spiky = spikeDiscardOf(daily);
          if (!spiky) {
            const chance = breakoutChanceOf(game);
            if (Number.isFinite(chance)) scored.push({ id: String(game.id), chance });
          }
        }
      }
    }
  }
  scored.sort((a, b) => b.chance - a.chance || (a.id < b.id ? -1 : 1));
  let picks = [];
  if (scored.length > 0) {
    const topChance = scored[0].chance;
    const matureCount = matureSlopes.length;
    let platformSlope = 0;
    if (matureCount >= 10) platformSlope = medianOf(matureSlopes);
    if (matureCount < 10 && activeSlopes.length > 0) platformSlope = medianOf(activeSlopes);
    const gateTripped =
      (platformSlope < -0.0165 && topChance < 0.45) ||
      (platformSlope < -0.01 && topChance < 0.3) ||
      (platformSlope < 0 && topChance < 0.24);
    if (!gateTripped) {
      let limit = MAX_PICKS;
      let bar = SMALL_BAR;
      if (matureCount >= 10) {
        limit = platformSlope >= 0.015 ? MAX_PICKS : platformSlope < 0 ? 4 : 8;
        bar = platformSlope >= 0.015 ? VIRAL_BAR : platformSlope < 0 ? QUIET_BAR : NORMAL_BAR;
      }
      const kept = [];
      for (const entry of scored) {
        if (entry.chance >= bar && kept.length < limit) kept.push(entry.id);
      }
      picks = kept;
    }
  }
  return picks;
};

const resolveDir = (rawDir) => {
  let resolvedDir = resolve(rawDir);
  try { resolvedDir = realpathSync(resolvedDir); } catch (linkErr) {
    resolvedDir = resolve(rawDir);
  }
  return resolvedDir;
};

const runRadar = () => {
  const argv = process.argv.slice(2);
  let inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  let outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  for (let idx = 0; idx < argv.length; idx += 1) {
    if (argv[idx] === "--input-dir" && idx + 1 < argv.length) inputDir = argv[idx + 1];
    if (argv[idx] === "--output-dir" && idx + 1 < argv.length) outputDir = argv[idx + 1];
  }
  const positional = argv.filter((arg) => !arg.startsWith("--"));
  if (positional.length >= 1) inputDir = positional[0];
  if (positional.length >= 2) outputDir = positional[1];
  const entryReal = realpathSync(process.argv[1]);
  if (!existsSync(entryReal)) {
    process.stderr.write("entry file missing\n");
    process.exitCode = 1;
    return;
  }
  const inputReal = resolveDir(inputDir);
  const outputReal = resolveDir(outputDir);
  if (!existsSync(inputReal)) {
    process.stderr.write(`input dir missing: ${inputReal}\n`);
    process.exitCode = 1;
    return;
  }
  mkdirSync(outputReal, { recursive: true });
  const names = readdirSync(inputReal).filter((name) => name.endsWith(".in")).sort();
  for (const name of names) {
    const caseId = basename(name, ".in");
    const inPath = join(inputReal, name);
    const outPath = join(outputReal, `${caseId}.out`);
    let parsed = null;
    let readOk = false;
    try { const rawText = readFileSync(inPath, "utf8"); parsed = JSON.parse(rawText); readOk = true; } catch (parseErr) {
      process.stderr.write(`cannot read ${inPath}: ${parseErr.message}\n`);
      readOk = false;
    }
    if (readOk && parsed !== null && typeof parsed === "object") {
      const picks = rankedPicksOf(parsed);
      writeFileSync(outPath, `${JSON.stringify({ ranked: picks })}\n`, "utf8");
    }
  }
};

runRadar();
