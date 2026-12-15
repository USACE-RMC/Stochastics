// Driver: runs hms-mutator's hms package (met.go, control.go, grid.go copied unchanged from bfd7459)
// and the storms CSV formatting statements of actions/full_simulation_sst.go on the committed fixtures.
// Usage: driver <fixtures-dir> <out-dir>
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/usace-cloud-compute/hms-mutator/hms"
)

type row struct {
	EventNumber int64  `json:"event_number"`
	StormPath   string `json:"storm_path"`
	X           string `json:"x"`
	Y           string `json:"y"`
	StormType   string `json:"storm_type"`
	StormDate   string `json:"storm_date"`
	BasinPath   string `json:"basin_path"`
}

type job struct {
	GridSource         string   `json:"grid_source"`
	GridEventIndex     int64    `json:"grid_event_index"`
	MetSource          string   `json:"met_source"`
	StormCenterX       string   `json:"storm_center_x"`
	StormCenterY       string   `json:"storm_center_y"`
	Normalize          bool     `json:"normalize"`
	AdditionalMinutes  int      `json:"additional_minutes"`
	ControlSource      string   `json:"control_source"`
	ControlHoursOffset int      `json:"control_hours_offset"`
	StormRows          []row    `json:"storm_rows"`
	FloatCorpus        []string `json:"float_corpus"`
}

// EventResult and the CSV statements below are copied from actions/full_simulation_sst.go (bfd7459);
// that package cannot be compiled here because it links GDAL and the cloud-compute SDK.
type EventResult struct {
	EventNumber int64
	StormPath   string
	X           float64
	Y           float64
	StormType   string
	StormDate   string
	BasinPath   string
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func parse(s string) float64 {
	v, err := strconv.ParseFloat(s, 64)
	check(err)
	return v
}

func main() {
	fixtures, out := os.Args[1], os.Args[2]
	check(os.MkdirAll(out, 0o755))
	raw, err := os.ReadFile(filepath.Join(fixtures, "source", os.Args[3]))
	check(err)
	var j job
	check(json.Unmarshal(raw, &j))

	gridBytes, err := os.ReadFile(filepath.Join(fixtures, j.GridSource))
	check(err)
	grid, err := hms.ReadGrid(gridBytes)
	check(err)
	ge, err := grid.SelectEventByIndex(j.GridEventIndex)
	check(err)
	te := hms.TempGridEvent{}
	for _, tempEvent := range grid.Temps { // the temperature lookup of GridFile.SelectEvent
		if strings.Contains(ge.Name, tempEvent.Name) {
			te = tempEvent
			break
		}
	}
	originalDss, _ := ge.OriginalDSSFile()
	ge.UpdateDSSFile("Storm")
	te.UpdateDSSFile("Storm")
	check(os.WriteFile(filepath.Join(out, "hms-mutator-event.grid"), grid.ToBytes(ge, te), 0o644))

	metBytes, err := os.ReadFile(filepath.Join(fixtures, j.MetSource))
	check(err)
	met, err := hms.ReadMet(metBytes)
	check(err)
	x, y := parse(j.StormCenterX), parse(j.StormCenterY)
	check(met.UpdateStormName(ge.Name))
	check(met.UpdateStormCenter(fmt.Sprintf("%f", x), fmt.Sprintf("%f", y)))

	controlBytes, err := os.ReadFile(filepath.Join(fixtures, j.ControlSource))
	check(err)
	control, err := hms.ReadControl(controlBytes)
	check(err)
	controlStart, err := control.AddHoursToStart(j.ControlHoursOffset)
	check(err)
	check(os.WriteFile(filepath.Join(out, "hms-mutator-event.control"), control.ToBytes(), 0o644))

	geStart, err := time.Parse("02Jan2006:1504", ge.StartTime)
	check(err)
	check(met.UpdatePrecipTimeShift(j.Normalize, controlStart, geStart, j.AdditionalMinutes))
	metOut, err := met.WriteBytes()
	check(err)
	check(os.WriteFile(filepath.Join(out, "hms-mutator-SST.met"), metOut, 0o644))

	results := make([]EventResult, 0)
	for _, r := range j.StormRows {
		results = append(results, EventResult{r.EventNumber, r.StormPath, parse(r.X), parse(r.Y), r.StormType, r.StormDate, r.BasinPath})
	}
	var sb strings.Builder
	sb.WriteString("event_number,storm_path,x,y,storm_type,storm_date,basin_path")
	for _, r := range results {
		sb.WriteString("\n")
		sb.WriteString(fmt.Sprintf("%v,%v,%v,%v,%v,%v,%v", r.EventNumber, r.StormPath, r.X, r.Y, r.StormType, r.StormDate, r.BasinPath))
	}
	check(os.WriteFile(filepath.Join(out, "hms-mutator-storms.csv"), []byte(sb.String()), 0o644))

	corpus := make([][3]string, 0)
	for _, h := range j.FloatCorpus {
		v := parse(h)
		corpus = append(corpus, [3]string{h, fmt.Sprintf("%v", v), fmt.Sprintf("%f", v)})
	}
	summary := map[string]any{
		"go":                    strings.TrimSpace(runtimeVersion()),
		"selected_grid":         ge.Name,
		"selected_start":        ge.StartTime,
		"original_dss_file":     originalDss,
		"control_start":         controlStart.Format("2006-01-02T15:04"),
		"float_text_v_and_f":    corpus,
	}
	encoded, err := json.MarshalIndent(summary, "", "  ")
	check(err)
	check(os.WriteFile(filepath.Join(out, "hms-mutator-run.json"), append(encoded, '\n'), 0o644))
	fmt.Println("ok")
}
