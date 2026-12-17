
import argparse
import json
import os
import re
import urllib.request
import urllib.error
from pathlib import Path

import cv2
import numpy as np
from rasterio.transform import xy
from shapely.geometry import LineString

from detect_rows_final import VineyardRowDetector


# ----------------------------------------------------------------------------
# 1. Detectia golurilor
# ----------------------------------------------------------------------------
class AgroGapDetector(VineyardRowDetector):

    def __init__(self, orthophoto_path, output_geojson_path=None,
                 min_gap_m=1.0, band_m=0.4, gap_width_m=0.5):
        super().__init__(orthophoto_path, output_geojson_path)
        self.min_gap_m = min_gap_m
        self.band_m = band_m
        self.gap_width_m = gap_width_m
        self.gaps = []
        self.row_geometries = []
        self.gaps_path = self.output_path.with_name(self.output_path.stem + "_gaps.geojson")

    def detect_gaps(self, row_geometries):
        print("\n🕳️  Detecting gaps along rows...")

        inv = ~self.transform
        h, w = self.vegetation_mask.shape
        band_px = max(1, int(round(self.band_m / self.pixel_size_m)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
        # un punct de pe axa randului e "acoperit" daca exista vegetatie in banda din jurul lui
        covered = cv2.dilate(self.vegetation_mask.astype(np.uint8), kernel).astype(bool)

        gaps = []
        for row_info in row_geometries:
            coords = list(row_info['geometry'].coords)
            c0, r0 = inv * coords[0]
            c1, r1 = inv * coords[-1]

            length_px = float(np.hypot(c1 - c0, r1 - r0))
            n = int(length_px) + 1
            if n < 2:
                continue

            cols = np.linspace(c0, c1, n)
            rows = np.linspace(r0, r1, n)
            ci = np.clip(np.round(cols).astype(int), 0, w - 1)
            ri = np.clip(np.round(rows).astype(int), 0, h - 1)
            present = covered[ri, ci]

            step_m = (length_px / (n - 1)) * self.pixel_size_m

            # intervale continue de "absent"
            absent = (~present).astype(np.int8)
            d = np.diff(np.concatenate([[0], absent, [0]]))
            starts = np.where(d == 1)[0]
            ends = np.where(d == -1)[0]

            for s, e in zip(starts, ends):
                gap_len_m = (e - s) * step_m
                if gap_len_m < self.min_gap_m:
                    continue

                mid = (s + e - 1) // 2
                lon, lat = xy(self.transform, rows[mid], cols[mid])
                seg = [xy(self.transform, rows[i], cols[i]) for i in (s, e - 1)]

                gaps.append({
                    'row_id': row_info['row_number'],
                    'length_m': float(gap_len_m),
                    'area_m2': float(gap_len_m * self.gap_width_m),
                    'centroid': (float(lon), float(lat)),
                    'geometry': LineString([[x, y] for x, y in seg]) if s != e - 1 else None,
                })

        self.gaps = gaps
        print(f"✅ Gaps found: {len(gaps)}")
        return gaps

    def gaps_to_geojson(self):
        features = []
        for i, g in enumerate(self.gaps, start=1):
            features.append({
                "type": "Feature",
                "properties": {
                    "gap_id": i,
                    "row_id": g['row_id'],
                    "length_m": round(g['length_m'], 2),
                    "area_m2": round(g['area_m2'], 2),
                    "centroid_lon": round(g['centroid'][0], 7),
                    "centroid_lat": round(g['centroid'][1], 7),
                },
                "geometry": {"type": "Point", "coordinates": list(g['centroid'])},
            })
        return {
            "type": "FeatureCollection",
            "name": f"{self.orthophoto_path.stem}_gaps",
            "crs": {"type": "name",
                    "properties": {"name": str(self.crs) if self.crs else "urn:ogc:def:crs:OGC:1.3:CRS84"}},
            "features": features,
        }

    def summarize(self, top_n=10):
        """Date masurate care merg catre agentul LLM."""
        total_row_m = sum(r['length_m'] for r in self.row_geometries)
        total_gap_m = sum(g['length_m'] for g in self.gaps)
        total_gap_m2 = sum(g['area_m2'] for g in self.gaps)
        rows_affected = len({g['row_id'] for g in self.gaps})

        per_row = {}
        for g in self.gaps:
            per_row[g['row_id']] = per_row.get(g['row_id'], 0) + g['length_m']
        worst_rows = sorted(per_row.items(), key=lambda kv: kv[1], reverse=True)[:5]

        largest = sorted(self.gaps, key=lambda g: g['length_m'], reverse=True)[:top_n]

        return {
            "rows_total": len(self.row_geometries),
            "rows_with_gaps": rows_affected,
            "row_length_total_m": round(total_row_m, 1),
            "gaps_count": len(self.gaps),
            "gaps_length_total_m": round(total_gap_m, 1),
            "gaps_area_total_m2": round(total_gap_m2, 1),
            "gaps_share_of_row_length_pct": round(100 * total_gap_m / total_row_m, 1) if total_row_m else 0.0,
            "worst_rows_by_gap_length_m": [{"row_id": r, "gap_length_m": round(l, 1)} for r, l in worst_rows],
            "largest_gaps": [{
                "row_id": g['row_id'],
                "length_m": round(g['length_m'], 2),
                "area_m2": round(g['area_m2'], 2),
                "lat": round(g['centroid'][1], 6),
                "lon": round(g['centroid'][0], 6),
            } for g in largest],
            "params": {"min_gap_m": self.min_gap_m, "band_m": self.band_m, "gap_width_m": self.gap_width_m},
        }

    def run_full(self):
        """Pipeline complet: randuri -> goluri. Returneaza (geojson_randuri, rezumat) sau None."""
        self.load_orthophoto()
        indices = self.create_vegetation_mask()

        angle = self.detect_orientation_original_method()
        peaks, rotated, rotation, spacing_px = self.detect_sample_rows_original_method(angle)
        positions = self.extrapolate_all_rows(peaks, spacing_px, rotated.shape)
        self.row_geometries = self.extract_row_geometries(positions, rotated, rotation)

        if not self.row_geometries:
            print("\n❌ No rows!")
            return None

        rows_geojson = self.create_geojson(self.row_geometries)
        self.save_geojson(rows_geojson)
        self.visualize(self.row_geometries, indices)

        self.detect_gaps(self.row_geometries)
        with open(self.gaps_path, 'w') as f:
            json.dump(self.gaps_to_geojson(), f, indent=2)
        print(f"✅ Saved: {self.gaps_path.name}")

        return rows_geojson, self.summarize()


# ----------------------------------------------------------------------------
# 2. Agent LLM (recomandari ancorate in date masurate + documente de referinta)
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = """Esti un consilier agronom pentru ferme mici. Primesti date MASURATE dintr-o \
ortofotoplanta (goluri in randuri) si, optional, fragmente din documente de bune practici.

Reguli:
- Foloseste doar cifrele din date. Nu inventa numere, suprafete sau coordonate.
- Daca un fragment de referinta nu sustine o afirmatie, spune clar ca e o recomandare generala, \
nu una sustinuta de document.
- Nu poti vedea cauza golurilor din imagine (boala, inghet, sol, daune mecanice). \
Formuleaza cauzele ca ipoteze de verificat pe teren, nu ca fapte.
- Raspunde in romana, concis, pentru un fermier, cu pasi practici in ordinea prioritatii.
- Structura: 1) Situatia (2-3 propozitii), 2) Prioritati (cu randurile/coordonatele concrete), \
3) Ce verifici pe teren, 4) Replantare/tratament, 5) Limite ale analizei."""


class GapAdvisor:

    def __init__(self, backend="ollama", model=None, base_url=None, knowledge_dir=None):
        self.backend = backend
        if backend == "ollama":
            self.model = model or os.environ.get("AGROGAP_MODEL", "qwen2.5:1.5b")
            self.base_url = (base_url or "http://localhost:11434").rstrip("/")
        elif backend == "openai":
            self.model = model or os.environ.get("AGROGAP_MODEL")
            self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
            if not self.model:
                raise RuntimeError("Pentru backend 'openai' da --model sau seteaza AGROGAP_MODEL.")
        else:
            raise ValueError("backend trebuie sa fie 'ollama' sau 'openai'")
        self.chunks = self._load_knowledge(knowledge_dir) if knowledge_dir else []

    # --- regasire simpla (suprapunere de cuvinte), fara dependente suplimentare ---
    @staticmethod
    def _tokens(text):
        return set(re.findall(r"\w{4,}", text.lower()))

    def _load_knowledge(self, directory):
        chunks = []
        for path in sorted(Path(directory).glob("**/*")):
            if path.suffix.lower() not in (".txt", ".md"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for para in re.split(r"\n\s*\n", text):
                para = para.strip()
                if len(para) > 80:
                    chunks.append({"source": path.name, "text": para[:1500]})
        print(f"📚 Loaded {len(chunks)} reference passages")
        return chunks

    def retrieve(self, query, k=4):
        if not self.chunks:
            return []
        q = self._tokens(query)
        scored = [(len(q & self._tokens(c["text"])), c) for c in self.chunks]
        scored = [sc for sc in scored if sc[0] > 0]
        scored.sort(key=lambda sc: sc[0], reverse=True)
        return [c for _, c in scored[:k]]

    def build_user_message(self, summary, crop, extra_context=""):
        refs = self.retrieve(f"{crop} goluri replantare randuri lipsa plante {extra_context}")
        ref_text = "\n\n".join(f"[{c['source']}] {c['text']}" for c in refs) if refs else "(niciun document de referinta furnizat)"

        return (
            f"Cultura: {crop}\n"
            f"{('Context suplimentar: ' + extra_context) if extra_context else ''}\n\n"
            f"DATE MASURATE (JSON):\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n\n"
            f"DOCUMENTE DE REFERINTA:\n{ref_text}\n\n"
            "Da recomandarea pentru fermier."
        )

    def _post(self, url, payload, headers=None):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"Nu pot contacta modelul la {url}: {e}") from e

    def _chat(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.backend == "ollama":
            out = self._post(f"{self.base_url}/api/chat", {
                "model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": 0.2},
            })
            return out["message"]["content"]

        key = os.environ.get("AGROGAP_API_KEY")
        if not key:
            raise RuntimeError("Seteaza variabila de mediu AGROGAP_API_KEY.")
        out = self._post(f"{self.base_url}/chat/completions",
                         {"model": self.model, "messages": messages, "temperature": 0.2},
                         headers={"Authorization": f"Bearer {key}"})
        return out["choices"][0]["message"]["content"]

    def advise(self, summary, crop="vita de vie", extra_context=""):
        if summary["gaps_count"] == 0:
            return "Nu au fost detectate goluri peste pragul setat. Nu este necesara replantarea pe baza acestei analize."
        return self._chat(SYSTEM_PROMPT, self.build_user_message(summary, crop, extra_context))


# ----------------------------------------------------------------------------
# 3. Rulare
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="AgroGap: randuri -> goluri -> recomandare LLM")
    ap.add_argument("orthophoto")
    ap.add_argument("--output", help="cale GeoJSON randuri (optional)")
    ap.add_argument("--crop", default="vita de vie")
    ap.add_argument("--knowledge", help="folder cu .txt/.md de bune practici (optional)")
    ap.add_argument("--context", default="", help="ex: 'plantat in 2024, soi Feteasca Neagra'")
    ap.add_argument("--min-gap", type=float, default=1.0, help="lungime minima gol (m)")
    ap.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--model", help="ex: qwen2.5:1.5b (ollama) sau llama-3.1-70b-versatile")
    ap.add_argument("--base-url", help="ex: http://localhost:11434 sau https://api.groq.com/openai/v1")
    ap.add_argument("--no-llm", action="store_true", help="doar detectie, fara recomandare")
    args = ap.parse_args()

    detector = AgroGapDetector(args.orthophoto, args.output, min_gap_m=args.min_gap)
    result = detector.run_full()
    if result is None:
        raise SystemExit(1)
    _, summary = result

    summary_path = detector.output_path.with_name(detector.output_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Saved: {summary_path.name}")

    if args.no_llm:
        return

    print("\n🤖 Asking advisor...")
    advice = GapAdvisor(args.backend, args.model, args.base_url, args.knowledge).advise(summary, args.crop, args.context)
    advice_path = detector.output_path.with_name(detector.output_path.stem + "_recomandare.md")
    advice_path.write_text(advice, encoding="utf-8")
    print(f"✅ Saved: {advice_path.name}\n")
    print(advice)


if __name__ == "__main__":
    main()