package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"golang.org/x/image/font"
	"golang.org/x/image/font/gofont/goregular"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
)

const tapeHeight = 35

var (
	fontFace20 font.Face
	fontFace16  font.Face
)

func initFonts() {
	tt, err := opentype.Parse(goregular.TTF)
	if err != nil {
		fmt.Fprintf(os.Stderr, "font parse: %v\n", err)
		os.Exit(1)
	}
	fontFace20, _ = opentype.NewFace(tt, &opentype.FaceOptions{Size: 20, DPI: 72})
	fontFace16, _ = opentype.NewFace(tt, &opentype.FaceOptions{Size: 16, DPI: 72})
}

func parseLine(line string) (timestamp string, low, high, step float64, powers []float64, ok bool) {
	fields := strings.Split(line, ",")
	for i := range fields {
		fields[i] = strings.TrimSpace(fields[i])
	}
	cleaned := make([]string, 0, len(fields))
	for _, f := range fields {
		if f != "" {
			cleaned = append(cleaned, f)
		}
	}
	if len(cleaned) < 7 {
		return
	}
	timestamp = cleaned[0] + " " + cleaned[1]
	low, err1 := strconv.ParseFloat(cleaned[2], 64)
	high, err2 := strconv.ParseFloat(cleaned[3], 64)
	step, err3 := strconv.ParseFloat(cleaned[4], 64)
	if err1 != nil || err2 != nil || err3 != nil {
		return
	}
	powers = make([]float64, 0, len(cleaned)-6)
	prev := 0.0
	for _, s := range cleaned[6:] {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil || math.IsInf(v, 0) || math.IsNaN(v) {
			v = prev
		}
		powers = append(powers, v)
		prev = v
	}
	ok = true
	return
}

func frange(start, stop, step float64) []float64 {
	n := int((stop-start)/step) + 1
	if n < 1 {
		n = 1
	}
	result := make([]float64, 0, n)
	for v := start; v <= stop+step*0.01; v += step {
		result = append(result, v)
	}
	return result
}

type scanMeta struct {
	freqs     []float64
	freqIndex map[float64]int
	times     []string
	timeIndex map[string]int
	minZ      float64
	maxZ      float64
	step      float64
	hist      [300]int64 // dB histogram: index 0 = -200dB, index 299 = +99dB
	totalSamp int64
}

func (m *scanMeta) percentileBounds(lowPct, highPct float64) (float64, float64) {
	lowCount := int64(float64(m.totalSamp) * lowPct)
	highCount := int64(float64(m.totalSamp) * highPct)
	lowDB, highDB := m.minZ, m.maxZ
	var cumulative int64
	for i, c := range m.hist {
		cumulative += c
		if cumulative >= lowCount && lowDB == m.minZ {
			lowDB = float64(i) - 200
		}
		if cumulative >= highCount {
			highDB = float64(i) - 200
			break
		}
	}
	return lowDB, highDB
}

// pass1 scans the file to discover frequencies, timestamps, and dB range
func pass1(path string) (*scanMeta, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	freqSet := make(map[float64]struct{})
	timeSet := make(map[string]struct{})
	var timeOrder []string
	minZ := 0.0
	maxZ := -200.0
	var step float64
	var hist [300]int64
	var totalSamp int64

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 256*1024), 1024*1024)
	for scanner.Scan() {
		ts, low, high, s, powers, ok := parseLine(scanner.Text())
		if !ok {
			continue
		}
		step = s
		if _, seen := timeSet[ts]; !seen {
			timeSet[ts] = struct{}{}
			timeOrder = append(timeOrder, ts)
		}
		cols := frange(low, high, s)
		if len(cols) > len(powers) {
			cols = cols[:len(powers)]
		}
		for _, freq := range cols {
			freqSet[freq] = struct{}{}
		}
		for _, p := range powers {
			if p < minZ {
				minZ = p
			}
			if p > maxZ {
				maxZ = p
			}
			bin := int(p) + 200
			if bin < 0 {
				bin = 0
			}
			if bin >= 300 {
				bin = 299
			}
			hist[bin]++
			totalSamp++
		}
	}

	freqs := make([]float64, 0, len(freqSet))
	for freq := range freqSet {
		freqs = append(freqs, freq)
	}
	sort.Float64s(freqs)

	freqIndex := make(map[float64]int, len(freqs))
	for i, freq := range freqs {
		freqIndex[freq] = i
	}

	timeIndex := make(map[string]int, len(timeOrder))
	for i, t := range timeOrder {
		timeIndex[t] = i
	}

	return &scanMeta{
		freqs:     freqs,
		freqIndex: freqIndex,
		times:     timeOrder,
		timeIndex: timeIndex,
		minZ:      minZ,
		maxZ:      maxZ,
		step:      step,
		hist:      hist,
		totalSamp: totalSamp,
	}, nil
}

// pass2 re-reads the file and paints heatmap pixels directly into img.
// decimate > 1 averages every N sweeps into one output row.
func pass2(path string, meta *scanMeta, img *image.RGBA, pal palette, minZ, maxZ float64, decimate int) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	width := len(meta.freqs)
	accum := make([]float64, width)
	curRow := make([]float64, width)
	var curTS string
	started := false
	sweepCount := 0 // sweeps accumulated so far
	outRow := 0     // next output row

	flushAccum := func() {
		if sweepCount == 0 {
			return
		}
		y := outRow + tapeHeight + 1
		if y >= img.Bounds().Dy() {
			return
		}
		scale := 1.0 / float64(sweepCount)
		for x := 0; x < width; x++ {
			img.SetRGBA(x, y, pal.lookup(accum[x]*scale, minZ, maxZ))
		}
		for i := range accum {
			accum[i] = 0
		}
		sweepCount = 0
		outRow++
	}

	addToAccum := func() {
		for x := 0; x < width; x++ {
			accum[x] += curRow[x]
		}
		sweepCount++
		if sweepCount >= decimate {
			flushAccum()
		}
		for i := range curRow {
			curRow[i] = 0
		}
	}

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 256*1024), 1024*1024)
	for scanner.Scan() {
		ts, low, high, step, powers, ok := parseLine(scanner.Text())
		if !ok {
			continue
		}
		if started && ts != curTS {
			addToAccum()
		}
		curTS = ts
		started = true

		cols := frange(low, high, step)
		if len(cols) > len(powers) {
			cols = cols[:len(powers)]
		}
		for i, freq := range cols {
			if fi, ok := meta.freqIndex[freq]; ok && i < len(powers) {
				curRow[fi] = powers[i]
			}
		}
	}
	if started {
		addToAccum()
		flushAccum()
	}
	return nil
}

type palette []color.RGBA

func defaultPalette() palette {
	p := make(palette, 256)
	for i := 0; i < 256; i++ {
		p[i] = color.RGBA{uint8(i), uint8(i), 50, 255}
	}
	return p
}

func charolastraPalette() palette {
	p := make(palette, 1024)
	for i := 0; i < 1024; i++ {
		g := float64(i) / 1023.0
		h := 0.65 - (g - 0.08)
		r, gr, b := hsvToRGB(h, 1.0, 0.2+g)
		p[i] = color.RGBA{clamp(r * 256), clamp(gr * 256), clamp(b * 256), 255}
	}
	return p
}

func twentePalette() palette {
	var p palette
	for i := 20; i < 100; i += 2 {
		p = append(p, color.RGBA{0, 0, uint8(i), 255})
	}
	for i := 0; i < 256; i++ {
		g := float64(i) / 255.0
		p = append(p, color.RGBA{uint8(g * 255), 0, uint8(g*155) + 100, 255})
	}
	for i := 0; i < 256; i++ {
		p = append(p, color.RGBA{255, uint8(i), 255, 255})
	}
	for i := 0; i < 100; i++ {
		p = append(p, color.RGBA{255, 255, 255, 255})
	}
	return p
}

func hsvToRGB(h, s, v float64) (float64, float64, float64) {
	h = h - math.Floor(h)
	if h < 0 {
		h += 1
	}
	i := int(h * 6)
	f := h*6 - float64(i)
	p := v * (1 - s)
	q := v * (1 - s*f)
	t := v * (1 - s*(1-f))
	switch i % 6 {
	case 0:
		return v, t, p
	case 1:
		return q, v, p
	case 2:
		return p, v, t
	case 3:
		return p, q, v
	case 4:
		return t, p, v
	default:
		return v, p, q
	}
}

func clamp(v float64) uint8 {
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return uint8(v)
}

func (p palette) lookup(z, minZ, maxZ float64) color.RGBA {
	if maxZ == minZ {
		return p[0]
	}
	tone := (z - minZ) / (maxZ - minZ)
	if tone < 0 {
		tone = 0
	}
	if tone > 1 {
		tone = 1
	}
	idx := int(tone * float64(len(p)-1))
	return p[idx]
}

func closestIndex(n float64, freqs []float64) int {
	i := sort.SearchFloat64s(freqs, n)
	if i == 0 {
		return 0
	}
	if i >= len(freqs) {
		return len(freqs) - 1
	}
	if math.Abs(freqs[i]-n) < math.Abs(freqs[i-1]-n) {
		return i
	}
	return i - 1
}

func closestIndexInterp(n float64, freqs []float64) (int, int, float64) {
	i := sort.SearchFloat64s(freqs, n)
	if i == 0 {
		return 0, 0, 0
	}
	if i >= len(freqs) {
		return len(freqs) - 1, len(freqs) - 1, 0
	}
	if freqs[i] == n {
		return i, i, 0
	}
	frac := (n - freqs[i-1]) / (freqs[i] - freqs[i-1])
	return i - 1, i, frac
}

func blendColor(pct float64, fg, bg color.RGBA) color.RGBA {
	return color.RGBA{
		uint8(float64(fg.R)*pct + float64(bg.R)*(1-pct)),
		uint8(float64(fg.G)*pct + float64(bg.G)*(1-pct)),
		uint8(float64(fg.B)*pct + float64(bg.B)*(1-pct)),
		255,
	}
}

func drawTapeLines(img *image.RGBA, freqs []float64, interval float64, y1, y2 int, used map[float64]bool) int {
	minF := freqs[0]
	maxF := freqs[len(freqs)-1]
	lowF := math.Floor(minF/interval) * interval
	highF := (1 + math.Floor(maxF/interval)) * interval
	hits := 0
	yellow := color.RGBA{255, 255, 0, 255}
	black := color.RGBA{0, 0, 0, 255}

	for f := lowF; f <= highF; f += interval {
		if f <= minF || f >= maxF {
			continue
		}
		hits++
		if used[f] {
			continue
		}
		x1, x2, frac := closestIndexInterp(f, freqs)
		if x1 == x2 {
			for y := y1; y <= y2; y++ {
				img.SetRGBA(x1, y, black)
			}
		} else {
			c1 := blendColor(frac, yellow, black)
			c2 := blendColor(1-frac, yellow, black)
			for y := y1; y <= y2; y++ {
				img.SetRGBA(x1, y, c1)
				img.SetRGBA(x2, y, c2)
			}
		}
		used[f] = true
	}
	return hits
}

func drawText(img *image.RGBA, x, y int, s string, face font.Face, fg color.RGBA) {
	d := &font.Drawer{
		Dst:  img,
		Src:  image.NewUniform(fg),
		Face: face,
		Dot:  fixed.P(x, y),
	}
	d.DrawString(s)
}

func drawShadowText(img *image.RGBA, x, y int, s string, face font.Face) {
	drawText(img, x+1, y+1, s, face, color.RGBA{0, 0, 0, 255})
	drawText(img, x, y, s, face, color.RGBA{255, 255, 255, 255})
}

func drawTapeText(img *image.RGBA, freqs []float64, interval float64, y int, used map[float64]bool) {
	minF := freqs[0]
	maxF := freqs[len(freqs)-1]
	lowF := math.Floor(minF/interval) * interval
	highF := (1 + math.Floor(maxF/interval)) * interval

	for f := lowF; f <= highF; f += interval {
		if used[f] {
			continue
		}
		if f <= minF || f >= maxF {
			continue
		}
		x := closestIndex(f, freqs)
		s := formatFreq(f, interval)
		adv := font.MeasureString(fontFace16, s)
		textW := adv.Ceil()
		drawText(img, x-textW/2, y+8, s, fontFace16, color.RGBA{0, 0, 0, 255})
		used[f] = true
	}
}

func formatFreq(f, interval float64) string {
	if interval >= 1e6 {
		return fmt.Sprintf("%gM", f/1e6)
	}
	if interval > 1000 {
		kHz := math.Mod(f/1e3, 1000)
		s := fmt.Sprintf("%gk", kHz)
		if strings.HasPrefix(s, "0") {
			return fmt.Sprintf("%gM", f/1e6)
		}
		return s
	}
	hz := math.Mod(f, 1000)
	s := fmt.Sprintf("%g", hz)
	if strings.HasPrefix(s, "0") {
		kHz := math.Mod(f/1e3, 1000)
		s = fmt.Sprintf("%gk", kHz)
		if strings.HasPrefix(s, "0") {
			return fmt.Sprintf("%gM", f/1e6)
		}
		return s
	}
	return s
}

func createLabels(img *image.RGBA, meta *scanMeta, minZ, maxZ float64, decimate int) {
	width := len(meta.freqs)

	// yellow tape background
	yellow := color.RGBA{255, 255, 0, 255}
	draw.Draw(img, image.Rect(0, 0, width, tapeHeight), image.NewUniform(yellow), image.Point{}, draw.Src)

	// find good label base interval
	labelBase := 1.0
	for i := 9; i >= 0; i-- {
		interval := math.Pow(10, float64(i))
		lowF := math.Floor(meta.freqs[0]/interval) * interval
		highF := (1 + math.Floor(meta.freqs[len(meta.freqs)-1]/interval)) * interval
		hits := 0
		for f := lowF; f <= highF; f += interval {
			if f > meta.freqs[0] && f < meta.freqs[len(meta.freqs)-1] {
				hits++
			}
		}
		if hits >= 4 {
			labelBase = interval
			break
		}
	}

	lineUsed := make(map[float64]bool)
	textUsed := make(map[float64]bool)
	scales := []struct {
		div float64
		y   int
	}{
		{1, 18}, {5, 23}, {10, 27}, {50, 30}, {100, 32}, {500, 33},
	}
	for _, sc := range scales {
		interval := labelBase / sc.div
		hits := drawTapeLines(img, meta.freqs, interval, sc.y, tapeHeight, lineUsed)
		if hits == 0 {
			continue
		}
		pixPerHit := float64(width) / float64(hits)
		if pixPerHit > 50 {
			drawTapeText(img, meta.freqs, interval, sc.y-10, textUsed)
		}
		if pixPerHit < 10 {
			break
		}
	}

	imgH := img.Bounds().Dy()
	drawShadowText(img, 2, imgH-55, fmt.Sprintf("Range: %.2fMHz - %.2fMHz", meta.freqs[0]/1e6, (meta.freqs[len(meta.freqs)-1]+meta.step)/1e6), fontFace16)
	drawShadowText(img, 2, imgH-35, fmt.Sprintf("Pixel: %.2fHz, dB range: %.1f to %.1f", meta.step, minZ, maxZ), fontFace16)
	rowLabel := fmt.Sprintf("Rows: %d sweeps", len(meta.times))
	if decimate > 1 {
		outRows := len(meta.times) / decimate
		if len(meta.times)%decimate != 0 {
			outRows++
		}
		rowLabel = fmt.Sprintf("Rows: %d sweeps -> %d (avg %d)", len(meta.times), outRows, decimate)
	}
	drawShadowText(img, 2, imgH-15, rowLabel, fontFace16)
}

// --- Signal analysis types and functions ---

type freqStats struct {
	count       int
	countActive int
	sumPower    float64
	sumPowerSq  float64
	sumPow3     float64
	sumPow4     float64
	maxPower    float64
	minPower    float64
}

type signalResult struct {
	FreqMHz      float64 `json:"freq_mhz"`
	BandwidthKHz float64 `json:"bandwidth_khz"`
	PeakDB       float64 `json:"peak_db"`
	MeanActiveDB float64 `json:"mean_active_db"`
	NoiseFloorDB float64 `json:"noise_floor_db"`
	SNRDB        float64 `json:"snr_db"`
	DutyCyclePct float64 `json:"duty_cycle_pct"`
	ActiveCount  int     `json:"active_count"`
	BurstCount   int     `json:"burst_count"`
	LongestBurst int     `json:"longest_burst"`
	Pattern      string  `json:"pattern"`
}

// passAnalyze streams through CSV accumulating per-frequency statistics.
// Three sub-passes: (1) basic stats, (2) detect overloaded sweeps, (3) count active excluding overloaded.
func passAnalyze(path string, meta *scanMeta, signalDB float64) ([]freqStats, []float64, error) {
	nFreqs := len(meta.freqs)
	nTimes := len(meta.times)

	// Sub-pass 1: compute basic stats (mean, variance, min, max)
	// Also accumulate per-timestamp power sums for overload detection
	stats := make([]freqStats, nFreqs)
	for i := range stats {
		stats[i].minPower = 999
		stats[i].maxPower = -999
	}
	timeSum := make([]float64, nTimes)
	timeCount := make([]int, nTimes)

	if err := scanCSVWithTime(path, meta, func(fi, ti int, p float64) {
		s := &stats[fi]
		s.count++
		s.sumPower += p
		s.sumPowerSq += p * p
		s.sumPow3 += p * p * p
		s.sumPow4 += p * p * p * p
		if p > s.maxPower {
			s.maxPower = p
		}
		if p < s.minPower {
			s.minPower = p
		}
		timeSum[ti] += p
		timeCount[ti]++
	}); err != nil {
		return nil, nil, err
	}

	// Detect overloaded sweeps: timestamps where mean power is abnormally high
	timeMeans := make([]float64, nTimes)
	var validTimeMeans []float64
	for i := 0; i < nTimes; i++ {
		if timeCount[i] > 0 {
			timeMeans[i] = timeSum[i] / float64(timeCount[i])
			validTimeMeans = append(validTimeMeans, timeMeans[i])
		}
	}
	sort.Float64s(validTimeMeans)
	medianTimeMean := validTimeMeans[len(validTimeMeans)/2]
	timeAbsDevs := make([]float64, len(validTimeMeans))
	for i, m := range validTimeMeans {
		timeAbsDevs[i] = math.Abs(m - medianTimeMean)
	}
	sort.Float64s(timeAbsDevs)
	timeMAD := timeAbsDevs[len(timeAbsDevs)/2] * 1.4826
	overloadThreshold := medianTimeMean + 6*timeMAD
	// Also require at least 2 dB above median to avoid over-filtering
	if overloadThreshold < medianTimeMean+2.0 {
		overloadThreshold = medianTimeMean + 2.0
	}

	overloaded := make([]bool, nTimes)
	overloadCount := 0
	for i := 0; i < nTimes; i++ {
		if timeMeans[i] > overloadThreshold {
			overloaded[i] = true
			overloadCount++
		}
	}
	if overloadCount > 0 {
		fmt.Fprintf(os.Stderr, "analysis: %d overloaded sweeps detected and masked\n", overloadCount)
	}

	// Compute per-frequency local noise floor from neighboring bins' means,
	// excluding outlier bins (birdies) that would inflate the noise estimate.
	localNoise := make([]float64, nFreqs)
	const windowSize = 50
	means := make([]float64, nFreqs)
	for i, s := range stats {
		if s.count > 0 {
			means[i] = s.sumPower / float64(s.count)
		}
	}

	// Identify birdie-like outlier means: compute global median and MAD of means
	allMeans := make([]float64, 0, nFreqs)
	for i, s := range stats {
		if s.count > 0 {
			allMeans = append(allMeans, means[i])
		}
	}
	sort.Float64s(allMeans)
	globalMedianMean := allMeans[len(allMeans)/2]
	absDevs := make([]float64, len(allMeans))
	for i, m := range allMeans {
		absDevs[i] = math.Abs(m - globalMedianMean)
	}
	sort.Float64s(absDevs)
	mad := absDevs[len(absDevs)/2] * 1.4826
	birdieThreshold := globalMedianMean + 4*mad // bins with mean > this are outliers

	scratch := make([]float64, 0, 2*windowSize+1)
	for i := 0; i < nFreqs; i++ {
		lo := i - windowSize
		if lo < 0 {
			lo = 0
		}
		hi := i + windowSize
		if hi >= nFreqs {
			hi = nFreqs - 1
		}
		scratch = scratch[:0]
		for j := lo; j <= hi; j++ {
			if stats[j].count > 0 && means[j] < birdieThreshold {
				scratch = append(scratch, means[j])
			}
		}
		if len(scratch) == 0 {
			// Fallback if all neighbors are outliers
			scratch = append(scratch, globalMedianMean)
		}
		sorted := make([]float64, len(scratch))
		copy(sorted, scratch)
		sort.Float64s(sorted)
		localNoise[i] = sorted[len(sorted)/2]
	}

	// Sub-pass 2: count active samples using per-frequency thresholds,
	// excluding overloaded timestamps
	if err := scanCSVWithTime(path, meta, func(fi, ti int, p float64) {
		if !overloaded[ti] && p > localNoise[fi]+signalDB {
			stats[fi].countActive++
		}
	}); err != nil {
		return nil, nil, err
	}

	return stats, localNoise, nil
}

// scanCSVWithTime reads the CSV and calls fn for each (freqIndex, timeIndex, power) tuple.
func scanCSVWithTime(path string, meta *scanMeta, fn func(fi, ti int, p float64)) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 256*1024), 1024*1024)
	for scanner.Scan() {
		ts, low, high, step, powers, ok := parseLine(scanner.Text())
		if !ok {
			continue
		}
		ti, exists := meta.timeIndex[ts]
		if !exists {
			continue
		}
		cols := frange(low, high, step)
		if len(cols) > len(powers) {
			cols = cols[:len(powers)]
		}
		for i, freq := range cols {
			fi, exists := meta.freqIndex[freq]
			if !exists || i >= len(powers) {
				continue
			}
			fn(fi, ti, powers[i])
		}
	}
	return scanner.Err()
}

// passDetail re-reads CSV to extract time series only for candidate frequency indices.
func passDetail(path string, meta *scanMeta, candidateIndices []int) (map[int][]float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	nTimes := len(meta.times)
	candSet := make(map[int]bool, len(candidateIndices))
	for _, fi := range candidateIndices {
		candSet[fi] = true
	}

	series := make(map[int][]float64, len(candidateIndices))
	for _, fi := range candidateIndices {
		series[fi] = make([]float64, nTimes)
	}

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 256*1024), 1024*1024)
	for scanner.Scan() {
		ts, low, high, step, powers, ok := parseLine(scanner.Text())
		if !ok {
			continue
		}
		ti, exists := meta.timeIndex[ts]
		if !exists {
			continue
		}
		cols := frange(low, high, step)
		if len(cols) > len(powers) {
			cols = cols[:len(powers)]
		}
		for i, freq := range cols {
			fi, exists := meta.freqIndex[freq]
			if !exists || i >= len(powers) || !candSet[fi] {
				continue
			}
			series[fi][ti] = powers[i]
		}
	}
	return series, scanner.Err()
}

// analyzeSignals runs the full analysis pipeline and returns detected signals.
func analyzeSignals(path string, meta *scanMeta, signalDB, minDuty, maxDuty float64) ([]signalResult, error) {
	// Pass: streaming stats with local noise floor
	fmt.Fprintf(os.Stderr, "analysis pass 1: streaming per-frequency statistics\n")
	stats, localNoise, err := passAnalyze(path, meta, signalDB)
	if err != nil {
		return nil, err
	}

	// Compute median variance across all frequencies (for birdie exclusion)
	var allVariances []float64
	for _, s := range stats {
		if s.count < 2 {
			continue
		}
		mean := s.sumPower / float64(s.count)
		variance := s.sumPowerSq/float64(s.count) - mean*mean
		if variance < 0 {
			variance = 0
		}
		allVariances = append(allVariances, variance)
	}
	sort.Float64s(allVariances)
	medianVariance := 0.0
	if len(allVariances) > 0 {
		medianVariance = allVariances[len(allVariances)/2]
	}

	// Identify candidates using per-frequency local noise
	var candidateIndices []int
	for fi, s := range stats {
		if s.count < 3 {
			continue
		}
		dutyCycle := float64(s.countActive) / float64(s.count)
		snr := s.maxPower - localNoise[fi]

		if dutyCycle < minDuty || dutyCycle > maxDuty {
			continue
		}
		if snr < signalDB {
			continue
		}
		if s.countActive < 3 {
			continue
		}

		// Birdie exclusion: constant signal with elevated mean and low variance
		mean := s.sumPower / float64(s.count)
		meanExcess := mean - localNoise[fi]
		if meanExcess > signalDB*0.5 {
			variance := s.sumPowerSq/float64(s.count) - mean*mean
			if variance < medianVariance*2.0 {
				continue
			}
		}

		candidateIndices = append(candidateIndices, fi)
	}

	// Faint signal recovery: frequencies with high kurtosis (non-Gaussian)
	// indicating intermittent signal even if below standard threshold.
	candidateSet := make(map[int]bool, len(candidateIndices))
	for _, ci := range candidateIndices {
		candidateSet[ci] = true
	}
	for fi, s := range stats {
		if s.count < 10 || candidateSet[fi] {
			continue
		}
		n := float64(s.count)
		mean := s.sumPower / n
		variance := s.sumPowerSq/n - mean*mean
		if variance <= 0 {
			continue
		}
		// Excess kurtosis from raw moments:
		// E[(X-mu)^4] = m4 - 4*mu*m3 + 6*mu^2*m2 - 3*mu^4
		m2 := s.sumPowerSq / n
		m3 := s.sumPow3 / n
		m4 := s.sumPow4 / n
		cm4 := m4 - 4*mean*m3 + 6*mean*mean*m2 - 3*mean*mean*mean*mean
		kurtosis := cm4/(variance*variance) - 3.0

		peakExcess := s.maxPower - localNoise[fi]
		dutyCycle := float64(s.countActive) / float64(s.count)
		if kurtosis > 4.0 && peakExcess > signalDB*0.75 && s.countActive >= 1 &&
			dutyCycle >= minDuty && dutyCycle <= maxDuty {
			candidateIndices = append(candidateIndices, fi)
		}
	}

	if len(candidateIndices) == 0 {
		fmt.Fprintf(os.Stderr, "analysis: no candidate signals found\n")
		return nil, nil
	}

	sort.Ints(candidateIndices)
	// Deduplicate
	deduped := candidateIndices[:1]
	for _, ci := range candidateIndices[1:] {
		if ci != deduped[len(deduped)-1] {
			deduped = append(deduped, ci)
		}
	}
	candidateIndices = deduped

	fmt.Fprintf(os.Stderr, "analysis: %d candidate frequency bins before merging\n", len(candidateIndices))

	// Merge adjacent bins into signal clusters BEFORE the detail pass
	// to reduce memory: only extract time series for peak bins (~100s, not ~1000s)
	type cluster struct {
		indices []int
	}
	var clusters []cluster
	mergeGap := int(12500 / meta.step) // ~12.5 kHz
	if mergeGap < 3 {
		mergeGap = 3
	}
	cur := cluster{indices: []int{candidateIndices[0]}}
	for i := 1; i < len(candidateIndices); i++ {
		if candidateIndices[i]-candidateIndices[i-1] <= mergeGap {
			cur.indices = append(cur.indices, candidateIndices[i])
		} else {
			clusters = append(clusters, cur)
			cur = cluster{indices: []int{candidateIndices[i]}}
		}
	}
	clusters = append(clusters, cur)

	// For wide clusters (>50 kHz), trim to just the peak region (±10 bins around peak)
	const maxBandwidthHz = 50000
	var trimmed []cluster
	for _, cl := range clusters {
		bw := meta.freqs[cl.indices[len(cl.indices)-1]] - meta.freqs[cl.indices[0]] + meta.step
		if bw <= maxBandwidthHz {
			trimmed = append(trimmed, cl)
		} else {
			bestIdx := 0
			bestPeak := stats[cl.indices[0]].maxPower
			for j, fi := range cl.indices {
				if stats[fi].maxPower > bestPeak {
					bestPeak = stats[fi].maxPower
					bestIdx = j
				}
			}
			lo := bestIdx - 10
			if lo < 0 {
				lo = 0
			}
			hi := bestIdx + 10
			if hi >= len(cl.indices) {
				hi = len(cl.indices) - 1
			}
			trimmed = append(trimmed, cluster{indices: cl.indices[lo : hi+1]})
		}
	}
	clusters = trimmed

	// Collect only the peak bin from each cluster for the detail pass
	detailIndices := make([]int, 0, len(clusters))
	for _, cl := range clusters {
		bestFi := cl.indices[0]
		bestPeak := stats[bestFi].maxPower
		for _, fi := range cl.indices[1:] {
			if stats[fi].maxPower > bestPeak {
				bestPeak = stats[fi].maxPower
				bestFi = fi
			}
		}
		detailIndices = append(detailIndices, bestFi)
	}

	fmt.Fprintf(os.Stderr, "analysis: %d signal clusters, extracting %d time series\n", len(clusters), len(detailIndices))

	// Temporal detail pass — only peak bins, not all candidates
	series, err := passDetail(path, meta, detailIndices)
	if err != nil {
		return nil, err
	}

	// Analyze each cluster
	nTimes := len(meta.times)
	var results []signalResult
	for _, cl := range clusters {
		// Find the dominant bin (highest peak)
		bestFi := cl.indices[0]
		bestPeak := stats[bestFi].maxPower
		for _, fi := range cl.indices[1:] {
			if stats[fi].maxPower > bestPeak {
				bestPeak = stats[fi].maxPower
				bestFi = fi
			}
		}

		s := stats[bestFi]
		nf := localNoise[bestFi]

		// Mean active power
		meanActive := nf
		if s.countActive > 0 {
			ts := series[bestFi]
			activeThresh := nf + signalDB
			sumActive := 0.0
			countActive := 0
			for _, p := range ts {
				if p > activeThresh {
					sumActive += p
					countActive++
				}
			}
			if countActive > 0 {
				meanActive = sumActive / float64(countActive)
			}
		}

		// Burst analysis on the dominant bin
		ts := series[bestFi]
		activeThresh := nf + signalDB
		active := make([]bool, nTimes)
		for i, p := range ts {
			active[i] = p > activeThresh
		}

		// Merge small gaps (≤3 inactive samples) into bursts
		burstVec := make([]bool, nTimes)
		copy(burstVec, active)
		for i := 0; i < nTimes; i++ {
			if !burstVec[i] {
				// Look for gap ≤3 between two active regions
				gapEnd := i
				for gapEnd < nTimes && !burstVec[gapEnd] {
					gapEnd++
				}
				gapLen := gapEnd - i
				if gapLen <= 3 && i > 0 && burstVec[i-1] && gapEnd < nTimes {
					for j := i; j < gapEnd; j++ {
						burstVec[j] = true
					}
				}
				i = gapEnd - 1
			}
		}

		// Count bursts and find longest
		burstCount := 0
		longestBurst := 0
		inBurst := false
		curLen := 0
		for _, b := range burstVec {
			if b {
				if !inBurst {
					burstCount++
					inBurst = true
					curLen = 0
				}
				curLen++
				if curLen > longestBurst {
					longestBurst = curLen
				}
			} else {
				inBurst = false
			}
		}

		// Pattern classification
		dutyCycle := float64(s.countActive) / float64(s.count)
		pattern := classifyPattern(active, burstVec, burstCount, dutyCycle, nTimes)

		// Check if this is a faint signal
		if s.maxPower-nf < signalDB && s.countActive < 3 {
			pattern += "(faint)"
		}

		// Center frequency (power-weighted centroid of cluster)
		centerFreq := 0.0
		totalWeight := 0.0
		for _, fi := range cl.indices {
			w := stats[fi].maxPower - localNoise[fi]
			if w < 0 {
				w = 0.01
			}
			centerFreq += meta.freqs[fi] * w
			totalWeight += w
		}
		if totalWeight > 0 {
			centerFreq /= totalWeight
		} else {
			centerFreq = meta.freqs[bestFi]
		}

		// Bandwidth
		bwHz := 0.0
		if len(cl.indices) > 1 {
			bwHz = meta.freqs[cl.indices[len(cl.indices)-1]] - meta.freqs[cl.indices[0]] + meta.step
		} else {
			bwHz = meta.step
		}

		results = append(results, signalResult{
			FreqMHz:      math.Round(centerFreq/1e6*1000) / 1000,
			BandwidthKHz: math.Round(bwHz/1e3*10) / 10,
			PeakDB:       math.Round(s.maxPower*10) / 10,
			MeanActiveDB: math.Round(meanActive*10) / 10,
			NoiseFloorDB: math.Round(nf*10) / 10,
			SNRDB:        math.Round((s.maxPower-nf)*10) / 10,
			DutyCyclePct: math.Round(dutyCycle*1000) / 10,
			ActiveCount:  s.countActive,
			BurstCount:   burstCount,
			LongestBurst: longestBurst,
			Pattern:      pattern,
		})
	}

	// Filter results by duty cycle bounds (safety net for cluster peak mismatch)
	minDutyPct := minDuty * 100
	maxDutyPct := maxDuty * 100
	filtered := results[:0]
	for _, r := range results {
		if r.DutyCyclePct >= minDutyPct && r.DutyCyclePct <= maxDutyPct {
			filtered = append(filtered, r)
		}
	}
	results = filtered

	// Sort by SNR descending
	sort.Slice(results, func(i, j int) bool {
		return results[i].SNRDB > results[j].SNRDB
	})

	return results, nil
}

func classifyPattern(active, burstVec []bool, burstCount int, dutyCycle float64, nTimes int) string {
	if burstCount == 0 {
		return "none"
	}
	if burstCount == 1 && dutyCycle > 0.6 {
		return "continuous"
	}

	// Bookend detection: compare activity in outer quartiles vs middle
	q := nTimes / 4
	outerActive := 0
	outerTotal := 0
	middleActive := 0
	middleTotal := 0
	for i := 0; i < nTimes; i++ {
		if i < q || i >= 3*q {
			outerTotal++
			if active[i] {
				outerActive++
			}
		} else {
			middleTotal++
			if active[i] {
				middleActive++
			}
		}
	}
	if outerTotal > 0 && middleTotal > 0 {
		outerDuty := float64(outerActive) / float64(outerTotal)
		middleDuty := float64(middleActive) / float64(middleTotal)
		if outerDuty > 0.05 && (middleDuty < 0.01 || outerDuty/middleDuty > 3) {
			return "bookend"
		}
	}

	if burstCount < 2 {
		return "sparse"
	}

	// Periodicity: check coefficient of variation of inter-burst gaps
	var gaps []int
	inBurst := false
	gapLen := 0
	for _, b := range burstVec {
		if b {
			if !inBurst && gapLen > 0 {
				gaps = append(gaps, gapLen)
			}
			inBurst = true
			gapLen = 0
		} else {
			inBurst = false
			gapLen++
		}
	}

	if len(gaps) >= 2 {
		sumG := 0.0
		for _, g := range gaps {
			sumG += float64(g)
		}
		meanG := sumG / float64(len(gaps))
		sumSq := 0.0
		for _, g := range gaps {
			d := float64(g) - meanG
			sumSq += d * d
		}
		stdG := math.Sqrt(sumSq / float64(len(gaps)))
		if meanG > 0 && stdG/meanG < 0.5 {
			return "periodic"
		}
	}

	return "sporadic"
}

func writeSignalsCSV(path string, results []signalResult) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	w := bufio.NewWriter(f)
	fmt.Fprintln(w, "freq_mhz,bandwidth_khz,peak_db,mean_active_db,noise_floor_db,snr_db,duty_cycle_pct,active_count,burst_count,longest_burst,pattern")
	for _, r := range results {
		fmt.Fprintf(w, "%.3f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%s\n",
			r.FreqMHz, r.BandwidthKHz, r.PeakDB, r.MeanActiveDB,
			r.NoiseFloorDB, r.SNRDB, r.DutyCyclePct,
			r.ActiveCount, r.BurstCount, r.LongestBurst, r.Pattern)
	}
	return w.Flush()
}

func writeSignalsJSON(path string, results []signalResult) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	return enc.Encode(results)
}

func main() {
	dbMin := flag.Float64("min", 0, "minimum dB (auto if not set)")
	dbMax := flag.Float64("max", 0, "maximum dB (auto if not set)")
	palName := flag.String("palette", "default", "color palette: default, charolastra, twente")
	outPath := flag.String("o", "", "output PNG path (default: input with .png)")
	decimate := flag.Int("decimate", 1, "average every N sweeps into one row")
	analyze := flag.Bool("analyze", false, "detect interesting signals and write -signals.csv and -signals.json")
	signalDBFlag := flag.Float64("signal-db", 6.0, "dB above noise floor to consider a sample active")
	minDutyFlag := flag.Float64("min-duty", 0.02, "minimum duty cycle for candidate signals")
	maxDutyFlag := flag.Float64("max-duty", 0.75, "maximum duty cycle (above this looks like a birdie)")
	flag.Parse()

	if flag.NArg() < 1 {
		fmt.Fprintf(os.Stderr, "Usage: rfheatmap [flags] input.csv\n")
		flag.PrintDefaults()
		os.Exit(1)
	}

	initFonts()
	inPath := flag.Arg(0)

	fmt.Fprintf(os.Stderr, "pass 1: scanning %s\n", inPath)
	meta, err := pass1(inPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	var minZ, maxZ float64
	if *dbMin != 0 || *dbMax != 0 {
		minZ = *dbMin
		maxZ = *dbMax
	} else {
		// auto-range using 1st/99th percentile to ignore outliers
		minZ, maxZ = meta.percentileBounds(0.01, 0.99)
		fmt.Fprintf(os.Stderr, "auto dB range (1st-99th percentile): %.1f to %.1f\n", minZ, maxZ)
	}

	fmt.Fprintf(os.Stderr, "x: %d, y: %d, dB: %.1f to %.1f\n", len(meta.freqs), len(meta.times), minZ, maxZ)

	if *analyze {
		results, err := analyzeSignals(inPath, meta, *signalDBFlag, *minDutyFlag, *maxDutyFlag)
		if err != nil {
			fmt.Fprintf(os.Stderr, "analysis error: %v\n", err)
			os.Exit(1)
		}
		if len(results) > 0 {
			stem := strings.TrimSuffix(inPath, ".csv")
			csvPath := stem + "-signals.csv"
			jsonPath := stem + "-signals.json"
			if err := writeSignalsCSV(csvPath, results); err != nil {
				fmt.Fprintf(os.Stderr, "error writing %s: %v\n", csvPath, err)
			} else {
				fmt.Fprintf(os.Stderr, "wrote %s (%d signals)\n", csvPath, len(results))
			}
			if err := writeSignalsJSON(jsonPath, results); err != nil {
				fmt.Fprintf(os.Stderr, "error writing %s: %v\n", jsonPath, err)
			} else {
				fmt.Fprintf(os.Stderr, "wrote %s\n", jsonPath)
			}
			for _, r := range results {
				fmt.Fprintf(os.Stderr, "  %.3f MHz  SNR %.1f dB  duty %.1f%%  bursts %d  pattern: %s\n",
					r.FreqMHz, r.SNRDB, r.DutyCyclePct, r.BurstCount, r.Pattern)
			}
		} else {
			fmt.Fprintf(os.Stderr, "analysis: no signals detected\n")
		}
	}

	// Free analysis memory before allocating the heatmap image
	runtime.GC()

	var pal palette
	switch *palName {
	case "charolastra":
		pal = charolastraPalette()
	case "twente":
		pal = twentePalette()
	default:
		pal = defaultPalette()
	}

	if *decimate < 1 {
		*decimate = 1
	}
	outRows := len(meta.times) / *decimate
	if len(meta.times)%*decimate != 0 {
		outRows++
	}
	if *decimate > 1 {
		fmt.Fprintf(os.Stderr, "decimating %d sweeps -> %d rows (averaging every %d)\n", len(meta.times), outRows, *decimate)
	}

	width := len(meta.freqs)
	imgH := tapeHeight + 1 + outRows
	img := image.NewRGBA(image.Rect(0, 0, width, imgH))
	draw.Draw(img, img.Bounds(), image.NewUniform(color.RGBA{0, 0, 0, 255}), image.Point{}, draw.Src)

	fmt.Fprintf(os.Stderr, "pass 2: rendering %dx%d\n", width, imgH)
	if err := pass2(inPath, meta, img, pal, minZ, maxZ, *decimate); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	createLabels(img, meta, minZ, maxZ, *decimate)

	out := *outPath
	if out == "" {
		out = strings.TrimSuffix(inPath, ".csv") + "-heatmap.png"
	}

	fmt.Fprintf(os.Stderr, "saving %s\n", out)
	f, err := os.Create(out)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		fmt.Fprintf(os.Stderr, "encode error: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "done: %dx%d\n", img.Bounds().Dx(), img.Bounds().Dy())
}
