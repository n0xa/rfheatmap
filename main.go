package main

import (
	"bufio"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"os"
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

func main() {
	dbMin := flag.Float64("min", 0, "minimum dB (auto if not set)")
	dbMax := flag.Float64("max", 0, "maximum dB (auto if not set)")
	palName := flag.String("palette", "default", "color palette: default, charolastra, twente")
	outPath := flag.String("o", "", "output PNG path (default: input with .png)")
	decimate := flag.Int("decimate", 1, "average every N sweeps into one row")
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
