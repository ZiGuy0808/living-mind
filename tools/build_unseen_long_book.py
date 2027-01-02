#!/usr/bin/env python3
"""Deterministic generator for a 50,000+ word unseen long-form book + held-out bench + study deck.

Produces:
  - A coherent original fictional technical chronicle (50k+ words)
  - A strictly separate 60-question held-out benchmark JSON (20 forward / 20 reverse / 20 multi-hop)
  - A bidirectional multi-angle study deck JSONL derived ONLY from chapter prose/facts

No MLX / no GPU. Pure stdlib.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Anti-leak filter (mirrors tools/build_codebase_deck.py contract)
# ---------------------------------------------------------------------------
_NGRAM_SIZE = 10


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def _ngrams(text: str, n: int = _NGRAM_SIZE) -> set[tuple[str, ...]]:
    toks = normalize_text(text).split()
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class AntiLeakFilter:
    """Rejects cards overlapping held-out questions by >=10-gram or normalized prompt."""

    def __init__(self, questions: list[str], ngram_size: int = _NGRAM_SIZE):
        self.questions = [str(q) for q in questions if str(q).strip()]
        self.ngram_size = ngram_size
        self.question_ngrams: set[tuple[str, ...]] = set()
        self.normalized_questions: list[str] = []
        for q in self.questions:
            self.question_ngrams |= _ngrams(q, ngram_size)
            nq = normalize_text(q)
            if nq:
                self.normalized_questions.append(nq)

    def leak_reason(self, prompt: str, completion: str) -> str | None:
        norm_prompt = normalize_text(prompt)
        if norm_prompt:
            for nq in self.normalized_questions:
                if norm_prompt == nq or nq in norm_prompt:
                    return "normalized_prompt_match"
        combined = f"{prompt} {completion}"
        if self.question_ngrams:
            overlap = _ngrams(combined, self.ngram_size) & self.question_ngrams
            if overlap:
                return "ngram_overlap"
        return None

    def filter_cards(self, cards: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
        kept: list[dict[str, str]] = []
        filtered = 0
        for card in cards:
            if self.leak_reason(card["prompt"], card["completion"]):
                filtered += 1
                continue
            kept.append(card)
        return kept, filtered


# ---------------------------------------------------------------------------
# Canonical fact table (20 chapters). Every fact is unique/invented.
# ---------------------------------------------------------------------------
CHAPTERS: list[dict[str, Any]] = [
    {
        "n": 1, "title": "The Keel of Kestrel Docks",
        "director": "Sylra Venn", "artifact": "Kestrel Keel-Plate", "code": "KV-1019",
        "metric": 417, "metric_unit": "rivet-count", "protocol": "Dock-Seal Protocol",
        "event": "First Hull Resonance Test", "location": "Kestrel Docks", "sector": "North Ring",
        "material": "cerilium alloy", "tool": "Torque Lattice Spanner",
    },
    {
        "n": 2, "title": "The Lattice of Orin Forge",
        "director": "Tomas Brill", "artifact": "Orin Lattice Frame", "code": "OF-2237",
        "metric": 88, "metric_unit": "beam-tolerance microns", "protocol": "Forge-Quench Protocol",
        "event": "Blue-Spark Tempering", "location": "Orin Forge", "sector": "East Crucible",
        "material": "vanner steel", "tool": "Quench-Arc Tongs",
    },
    {
        "n": 3, "title": "The Vault of Mira Archive",
        "director": "Naleen Quorst", "artifact": "Mira Ledger Core", "code": "MA-3391",
        "metric": 1204, "metric_unit": "indexed schematics", "protocol": "Archive-Lock Protocol",
        "event": "Silent Index Census", "location": "Mira Archive", "sector": "Central Stacks",
        "material": "glass-etch plates", "tool": "Index Stylus",
    },
    {
        "n": 4, "title": "The Signal of Pela Beacon",
        "director": "Iven Daro", "artifact": "Pela Beacon Array", "code": "PB-4410",
        "metric": 63, "metric_unit": "signal channels", "protocol": "Beacon-Sync Protocol",
        "event": "Dawn Frequency Alignment", "location": "Pela Beacon Tower", "sector": "South Spire",
        "material": "quartz resonators", "tool": "Frequency Caliper",
    },
    {
        "n": 5, "title": "The Crucible of Hex Foundry",
        "director": "Ressa Kelm", "artifact": "Hex Crucible Basin", "code": "HF-5572",
        "metric": 932, "metric_unit": "degrees kelvin limit", "protocol": "Crucible-Purge Protocol",
        "event": "Molten Seal Ceremony", "location": "Hex Foundry", "sector": "Lower Kiln",
        "material": "basalt-laced iron", "tool": "Purge-Ladle Mk3",
    },
    {
        "n": 6, "title": "The Transit of Juno Rail",
        "director": "Calder Myn", "artifact": "Juno Rail Carriage", "code": "JR-6628",
        "metric": 54, "metric_unit": "kilometers of track", "protocol": "Rail-Brake Protocol",
        "event": "First Cargo Descent", "location": "Juno Rail Depot", "sector": "West Transit",
        "material": "carbon-runner rails", "tool": "Brake-Tension Gauge",
    },
    {
        "n": 7, "title": "The Observatory of Luma Spire",
        "director": "Orrin Sable", "artifact": "Luma Lens Assembly", "code": "LS-7744",
        "metric": 17, "metric_unit": "lens segments", "protocol": "Lens-Polish Protocol",
        "event": "Starlight Calibration Night", "location": "Luma Spire", "sector": "Upper Crown",
        "material": "beryl-glass lenses", "tool": "Polish Gimbal",
    },
    {
        "n": 8, "title": "The Engine of Varo Bay",
        "director": "Petra Voss", "artifact": "Varo Thrust Core", "code": "VB-8815",
        "metric": 306, "metric_unit": "thrust-hours rating", "protocol": "Thrust-Ignition Protocol",
        "event": "Cold-Start Ignition Trial", "location": "Varo Engine Bay", "sector": "Aft Chamber",
        "material": "tungsten nozzle rings", "tool": "Ignition Probe",
    },
    {
        "n": 9, "title": "The Garden of Thalen Dome",
        "director": "Mirae Sol", "artifact": "Thalen Hydroponic Array", "code": "TD-9903",
        "metric": 2400, "metric_unit": "nutrient-cycles per day", "protocol": "Canopy-Mist Protocol",
        "event": "First Bloom Harvest", "location": "Thalen Dome", "sector": "Green Ring",
        "material": "aerogel planters", "tool": "Mist-Regulator Valve",
    },
    {
        "n": 10, "title": "The Armory of Drek Hold",
        "director": "Bren Talik", "artifact": "Drek Plate Rack", "code": "DH-1007",
        "metric": 75, "metric_unit": "armor plates", "protocol": "Hold-Inventory Protocol",
        "event": "Midnight Muster Count", "location": "Drek Hold", "sector": "Guard Quarter",
        "material": "laminated ceramite", "tool": "Inventory Scanner Wand",
    },
    {
        "n": 11, "title": "The Reactor of Nyx Core",
        "director": "Selene Arct", "artifact": "Nyx Containment Shell", "code": "NC-1138",
        "metric": 512, "metric_unit": "coolant-liters capacity", "protocol": "Containment-Flush Protocol",
        "event": "Blue-Dawn Containment Test", "location": "Nyx Core Reactor", "sector": "Inner Vault",
        "material": "lead-glass shielding", "tool": "Flush-Valve Key",
    },
    {
        "n": 12, "title": "The Bridge of Cassin Span",
        "director": "Doran Pike", "artifact": "Cassin Span Truss", "code": "CS-1275",
        "metric": 38, "metric_unit": "support pylons", "protocol": "Span-Load Protocol",
        "event": "Wind-Shear Stress Trial", "location": "Cassin Span", "sector": "Outer Walkway",
        "material": "titanium-strand cables", "tool": "Tension Harmonica",
    },
    {
        "n": 13, "title": "The Dock of Fenn Harbor",
        "director": "Lysa Corin", "artifact": "Fenn Mooring Clamp", "code": "FH-1316",
        "metric": 29, "metric_unit": "mooring berths", "protocol": "Mooring-Latch Protocol",
        "event": "Twin-Comet Arrival", "location": "Fenn Harbor", "sector": "Tide Gate",
        "material": "salt-cured bronze", "tool": "Latch-Torque Driver",
    },
    {
        "n": 14, "title": "The Lab of Quill Annex",
        "director": "Emric Dane", "artifact": "Quill Sample Centrifuge", "code": "QA-1490",
        "metric": 640, "metric_unit": "sample-vials capacity", "protocol": "Sample-Spin Protocol",
        "event": "Alloy Purity Run", "location": "Quill Annex Lab", "sector": "Research Wing",
        "material": "borosilicate vials", "tool": "Centrifuge Key",
    },
    {
        "n": 15, "title": "The Tower of Riven Watch",
        "director": "Hestia Row", "artifact": "Riven Warning Bell", "code": "RW-1522",
        "metric": 12, "metric_unit": "watch shifts", "protocol": "Watch-Alert Protocol",
        "event": "Crimson-Eclipse Drill", "location": "Riven Watch Tower", "sector": "Sky Rim",
        "material": "bronze-cast bell", "tool": "Signal Hammer",
    },
    {
        "n": 16, "title": "The Hall of Soren Assembly",
        "director": "Kael Drumm", "artifact": "Soren Charter Stone", "code": "SA-1661",
        "metric": 96, "metric_unit": "charter clauses", "protocol": "Assembly-Quorum Protocol",
        "event": "Unanimous Accord Vote", "location": "Soren Assembly Hall", "sector": "Civic Plaza",
        "material": "marble-steel composite", "tool": "Quorum Ledger",
    },
    {
        "n": 17, "title": "The Mine of Olt Deep",
        "director": "Garrin Holt", "artifact": "Olt Ore Cart", "code": "OD-1709",
        "metric": 843, "metric_unit": "ore-kilograms per haul", "protocol": "Deep-Vent Protocol",
        "event": "Seam-Seven Breakthrough", "location": "Olt Deep Mine", "sector": "Seam Seven",
        "material": "black-iron ore", "tool": "Vent-Mask Regulator",
    },
    {
        "n": 18, "title": "The Galley of Pimm Canteen",
        "director": "Yara Finch", "artifact": "Pimm Ration Kettle", "code": "PC-1844",
        "metric": 560, "metric_unit": "meals per cycle", "protocol": "Ration-Heat Protocol",
        "event": "Harvest-Supper Service", "location": "Pimm Canteen", "sector": "Commons Row",
        "material": "enameled copper", "tool": "Heat-Ladle",
    },
    {
        "n": 19, "title": "The Press of Tyra Mint",
        "director": "Joss Ember", "artifact": "Tyra Coin Die", "code": "TM-1955",
        "metric": 108, "metric_unit": "coins per minute", "protocol": "Mint-Stamp Protocol",
        "event": "First-Strike Minting", "location": "Tyra Mint Press", "sector": "Ledger Court",
        "material": "silver-nickel blanks", "tool": "Stamp-Anvil",
    },
    {
        "n": 20, "title": "The Gate of Wren Portal",
        "director": "Veya Marsh", "artifact": "Wren Gate Wheel", "code": "WP-2001",
        "metric": 7, "metric_unit": "locking pins", "protocol": "Portal-Seal Protocol",
        "event": "Final Dusk Lockdown", "location": "Wren Portal Gate", "sector": "Boundary Arch",
        "material": "cold-forged iron", "tool": "Pin-Setting Rod",
    },
]

# ---------------------------------------------------------------------------
# Prose generation (deterministic, chapter-specific)
# ---------------------------------------------------------------------------

def _w(*parts: str) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def _chapter_opening(c: dict[str, Any]) -> str:
    return _w(
        f"Chapter {c['n']}: {c['title']}.",
        f"This record opens in {c['location']}, within the {c['sector']} of the Veridian Orbital Shipyard,",
        f"where Director {c['director']} kept the daily ledger with a hand that never rushed and never guessed.",
        f"The central artifact of this chapter is the {c['artifact']}, a piece so familiar to the crews that",
        f"its silhouette served as a landmark during shift changes. The shipyard had grown around such objects,",
        f"layer by layer, until every corridor carried the memory of a decision made under pressure.",
        f"{c['director']} understood that a place like {c['location']} did not run on grand speeches but on routines",
        f"that could survive fatigue, bad weather, and the small emergencies that arrived without warning.",
        f"The {c['sector']} was never the quietest corner of Veridian, yet it became the most reliable because",
        f"its workers treated consistency as a craft. When newcomers asked what held the station together,",
        f"the veterans pointed first to the {c['artifact']} and second to the discipline of the people who tended it.",
        f"This chapter preserves that discipline in plain language, so no later auditor would need to guess how",
        f"{c['location']} earned its reputation. The story begins not with a disaster but with a careful morning",
        f"inspection, the kind that prevents disasters from earning names. {c['director']} walked the floor,",
        f"checked the seals, listened for the wrong hum, and confirmed that the day's work could begin without",
        f"borrowing luck from tomorrow. The record that follows is therefore both technical and human:",
        f"technical because every measurement mattered, human because someone had to care enough to write it down.",
    )


def _chapter_technical(c: dict[str, Any]) -> str:
    return _w(
        f"The technical identity of this chapter is anchored by code {c['code']}, assigned to the {c['artifact']}",
        f"after the second verification pass. The code was never reused, never shared with another station, and",
        f"never written informally; clerks were trained to speak it in full so a tired ear could not mistake it",
        f"for a neighbor's file. Built primarily from {c['material']}, the artifact demanded a handling rhythm that",
        f"rewarded patience. The crew relied on the {c['tool']} for the most delicate adjustments, because the tool's",
        f"grip matched the tolerances of the work and reduced the chance of a costly slip. A single reading defined",
        f"the operating envelope: {c['metric']} {c['metric_unit']}, a figure copied into the morning slate and the",
        f"evening ledger alike. No shift lead was allowed to round that value, and no apprentice was allowed to",
        f"quote it from memory without checking the board. The governing procedure was the {c['protocol']}, a sequence",
        f"of checks that told the crew when to proceed, when to pause, and when to call {c['director']} to the floor.",
        f"The protocol's name was spoken before every critical step, not as ceremony but as a guard against",
        f"shortcut thinking. In Veridian practice, a named protocol was a promise: it meant the steps had been argued",
        f"over, tested, and written down in the plainest words available. The {c['protocol']} earned its place by",
        f"preventing confusion when the room was loud and the schedule was tight. Under that discipline the {c['artifact']}",
        f"remained stable, the {c['material']} held its shape, and the {c['tool']} left marks only where marks belonged.",
        f"Every entry that mentions {c['code']} therefore points back to the same physical truth: a real object, in a real",
        f"place, held to a standard that could be measured.",
    )


def _chapter_event(c: dict[str, Any]) -> str:
    return _w(
        f"The defining event recorded here is the {c['event']}, conducted at {c['location']} under the supervision of",
        f"Director {c['director']}. The event did not appear out of nowhere; it was the scheduled proof that weeks of",
        f"quiet preparation had produced something trustworthy. On the morning of the {c['event']}, the crew arrived early,",
        f"checked the {c['tool']}, and walked the {c['protocol']} step by step before opening the floor to observers.",
        f"The {c['artifact']} was inspected one last time, its {c['material']} surfaces cleaned and its fittings rechecked.",
        f"When the signal came, the room settled into the kind of silence that only disciplined teams can hold.",
        f"The procedure moved forward without drama, which was precisely the outcome {c['director']} wanted.",
        f"A dramatic test is often a failed test in disguise; a quiet one means the preparation was honest.",
        f"Observers from neighboring sectors later cited the {c['event']} as the example to imitate when training new crews.",
        f"They noted that the {c['protocol']} had been followed exactly, that code {c['code']} had been read aloud at each",
        f"checkpoint, and that the final reading of {c['metric']} {c['metric_unit']} matched the ledger prediction.",
        f"The success of the {c['event']} did not make {c['location']} complacent. Instead it sharpened the local habit of",
        f"writing things down. {c['director']} insisted that every lesson be captured while the details were still warm,",
        f"because memory without notes turns into folklore. The archive copy of this chapter therefore ends the event section",
        f"with a simple claim: the {c['artifact']} passed its test, the crew kept its discipline, and the {c['sector']} learned",
        f"something it could teach.",
    )


_LOG_TEMPLATES = [
    "Log entry {k} at {location}. Director {director} began the shift by reading the board aloud, confirming code {code} for the {artifact}. The crew checked the {material} surfaces and recorded {metric} {metric_unit} before touching the {tool}. No one argued with the number because the {protocol} required the measurement to be visible to the whole room. This habit kept small errors from hiding inside polite silence. The {sector} team moved slowly on purpose, treating speed as a reward earned only after accuracy. By mid-shift the {artifact} was stable, and the notes showed no drift from the morning baseline. A visiting clerk asked why the routine felt strict, and {director} answered that strict routines make calm emergencies. The day's record closed with the same code it opened with: {code}.",
    "Log entry {k} at {location}. The {event} remained the reference point for every decision in this shift. When a junior technician rushed the setup, {director} paused the line and asked for the {protocol} by name. The pause was brief but decisive. The {tool} was reset, the {material} fittings were re-seated, and the crew verified {metric} {metric_unit} against the ledger. Because the {artifact} carried code {code}, the checklist was easy to retrieve and impossible to confuse with another station's file. The {sector} crew learned again that the ritual is not overhead; it is the work. After the reset, the process ran smoothly and the room regained its rhythm. The supervisor noted that calm is a technical output, not a personality trait. The entry ends with a clear observation: the {protocol} prevented a small hurry from becoming a large mistake.",
    "Log entry {k} at {location}. Supply records for the {sector} listed {material} as the critical stock item for the {artifact}. {director} counted the reserves personally, not because of distrust but because inventory is part of safety. The {tool} was cleaned, calibrated, and returned to its hook before the next shift could claim it. A clerk recited code {code} and matched it to the {event} report, confirming the chain of custody. The measured value of {metric} {metric_unit} was copied twice, once into the slate and once into the bound ledger. The {protocol} requires this double copy, and the crew had learned that the second copy is the one that saves you. In the quiet after the count, the {location} felt orderly in a way that visitors often mistook for simplicity. It was not simple; it was practiced. The practice is what kept Veridian alive.",
    "Log entry {k} at {location}. A review of the {event} showed that the {artifact} behaved exactly as predicted. Director {director} credited the result to the crew's respect for the {protocol} rather than to luck. The {tool} left clean marks on the {material}, and the inspection lamp revealed no hidden fractures. Code {code} was stamped on the margin of the report so future readers would find the right file on the first try. The reading of {metric} {metric_unit} was announced by two voices at once, a small redundancy that the {sector} had adopted after an earlier near-miss elsewhere in the yard. The redundancy sounded ceremonial, but it caught transcription errors. This is the kind of detail that separates a famous station from a merely busy one. {location} chose to be famous for reliability, and reliability is mostly the sum of small redundancies.",
    "Log entry {k} at {location}. During the handoff, the outgoing lead told the incoming lead to trust the {protocol} more than intuition. The incoming lead nodded, checked the {artifact}, and asked for the latest figure. The answer was {metric} {metric_unit}, unchanged and therefore reassuring. Director {director} listened from the doorway and allowed the handoff to proceed without interruption because the crew was doing it right. The {tool} was signed out, the {material} waste was cleared, and the code {code} was entered into the shift ticket. The {sector} ran on these visible actions, each one small enough to finish and important enough to matter. Later, when the {event} was discussed at supper, the crew described it as uneventful. In Veridian, uneventful was the highest compliment a technical team could give.",
    "Log entry {k} at {location}. Maintenance day at {location} always began with the {protocol} posted on the wall. {director} asked a new apprentice to explain why code {code} belonged to the {artifact} and not to any other device. The apprentice answered correctly and earned the right to carry the {tool} for the inspection. Together they measured {metric} {metric_unit} and confirmed the reading against the previous shift. The {material} housing showed normal wear and no surprises. The crew then reviewed the {event} notes, looking for any step that depended on memory rather than evidence. They found none, which meant the documentation was doing its job. The {sector} valued this kind of boredom because boredom meant the system was stable. Stability, in turn, meant the shipyard could plan tomorrow with confidence.",
    "Log entry {k} at {location}. An auditor from the central office visited {location} and asked to see the raw record for the {artifact}. Director {director} produced the ledger, pointed to code {code}, and walked the auditor through the {protocol}. The auditor checked the {tool} calibration tag, inspected the {material} joints, and asked for the defining metric. The crew answered {metric} {metric_unit} without hesitation because the number lived on the board, not in someone's head. The auditor then asked about the {event} and was shown the signed witness sheet. Satisfied, the auditor wrote that the {sector} was a model of disciplined practice. The compliment mattered less than the method that earned it. Methods survive personnel changes; compliments do not.",
    "Log entry {k} at {location}. Weather alarms sounded in the outer ring, but work in {location} continued under the {protocol}. Director {director} told the crew to secure the {artifact} and confirm code {code} before taking any reading. The {tool} was tethered, the {material} covers were latched, and the team measured {metric} {metric_unit} twice to be safe. The {event} had taught them that calm procedure beats hurried reaction. Even with the alarms, the {sector} floor stayed orderly because everyone knew the next step. After the all-clear, the crew finished the log and noted that the safeguards held. The note was short, factual, and proud. It said, in effect, that good training looks like ordinary work on a difficult day.",
    "Log entry {k} at {location}. The weekly review compared this chapter's records with neighboring stations. Only {location} reported the specific combination of code {code}, {metric} {metric_unit}, and the {artifact} under Director {director}. That uniqueness made cross-filing errors unlikely, but {director} still insisted on the {protocol} for every shift. The {tool} was inspected for wear, and the {material} components were cleaned according to the schedule. The crew reread the {event} report and underlined the moment when the reading held steady. The {sector} prized steady readings because they meant the underlying system was healthy. A healthy system, {director} reminded them, is built from boring decisions repeated well. The log closed with a reminder to teach the next crew the same boring decisions.",
    "Log entry {k} at {location}. On the final shift of this record, Director {director} gathered the crew beside the {artifact} and thanked them for honoring the {protocol}. The {tool} was stored, the {material} surfaces were covered, and the board still showed {metric} {metric_unit}. Code {code} was entered one last time, matching the file opened on the first day. The {event} had become part of local teaching, a story told to explain why the {sector} insists on careful work. New workers would inherit the numbers, the names, and the habits, but they would only keep the station safe by practicing the habits. {location} ended the chapter the way it began: with a measured check, a written record, and no shortcuts. That is how Veridian turns work into memory.",
]


def _chapter_continuity(c: dict[str, Any]) -> str:
    return _w(
        f"Continuity note for Chapter {c['n']}. To keep the long chronicle consistent, the archivekeepers cross-referenced",
        f"this chapter with the yard's master index. The index line for {c['location']} repeats the same anchors in fixed order:",
        f"director {c['director']}, artifact {c['artifact']}, code {c['code']}, protocol {c['protocol']}, event {c['event']},",
        f"metric {c['metric']} {c['metric_unit']}, material {c['material']}, tool {c['tool']}, sector {c['sector']}.",
        f"This redundancy was deliberate. A chronicle that spans decades will be copied by hand, recopied into ledgers,",
        f"and quoted in training rooms where noise and haste can distort memory. By repeating the anchors in a stable format,",
        f"the archive made it harder for a tired clerk to swap one station's facts with another's. The continuity note also",
        f"records how the chapter should be taught: begin with the place, name the owner, show the artifact, read the code,",
        f"state the metric, then explain the protocol and the event. Students who followed this order could recall the chapter",
        f"without guessing, because each fact gave the next fact a place to sit. Teachers at Veridian liked to say that memory",
        f"is architecture. In that sense {c['location']} was not just a setting but a scaffold for recall. The scaffold works",
        f"only when every beam is labeled. {c['code']} labels the beam. {c['director']} names the hand that maintained it.",
        f"{c['metric']} {c['metric_unit']} measures the load it carried. The {c['event']} proves the scaffold held when tested.",
        f"Future indexers were instructed to preserve this exact bundle of facts whenever they summarized Chapter {c['n']}.",
    )


def _chapter_closing(c: dict[str, Any]) -> str:
    return _w(
        f"Closing note for Chapter {c['n']}. The archivekeepers of Veridian treated this chapter as a reference case",
        f"because it joined a clear place, a clear owner, and a clear measurement. {c['location']} in the {c['sector']}",
        f"was overseen by Director {c['director']}, who remained accountable for the {c['artifact']} and its code {c['code']}.",
        f"The governing routine was the {c['protocol']}, the trusted implement was the {c['tool']}, and the working",
        f"material was {c['material']}. The defining measure of {c['metric']} {c['metric_unit']} anchored the technical record,",
        f"while the {c['event']} anchored the story people told afterward. When later crews asked how to keep a station honest,",
        f"the answer was to copy this pattern: name the owner, name the artifact, name the code, measure the value,",
        f"follow the protocol, and write down the event while witnesses are still present. That pattern is why the",
        f"Veridian Orbital Shipyard could grow without losing itself. Each chapter is small, but together they form a map",
        f"of dependable work. The map is only useful if it is specific. This chapter is specific. It says that {c['director']}",
        f"kept {c['location']} steady, that the {c['artifact']} answered to {c['code']}, and that the {c['event']} proved the",
        f"discipline was real. Future readers may never visit the {c['sector']}, but if they read this record carefully they",
        f"will know exactly what was built there, how it was kept, and why it mattered to the shipyard's long memory.",
    )


def build_book_chapters() -> list[dict[str, Any]]:
    chapters = []
    for c in CHAPTERS:
        paras = [_chapter_opening(c), _chapter_technical(c), _chapter_event(c)]
        for i, tmpl in enumerate(_LOG_TEMPLATES, start=1):
            paras.append(tmpl.format(k=i, **c))
        paras.append(_chapter_continuity(c))
        paras.append(_chapter_closing(c))
        text = "\n\n".join(paras)
        chapters.append({**c, "text": text, "word_count": len(text.split())})
    return chapters


def render_book_markdown(chapters: list[dict[str, Any]]) -> str:
    header = (
        "# The Archives of Veridian Orbital Shipyard\n\n"
        "A deterministic long-form fictional technical chronicle in twenty chapters. "
        "Every chapter records a unique station, director, artifact, code, metric, protocol, and event.\n\n"
    )
    body = []
    for ch in chapters:
        body.append(f"## Chapter {ch['n']}: {ch['title']}\n\n{ch['text']}")
    return header + "\n\n".join(body) + "\n"

# ---------------------------------------------------------------------------
# Held-out benchmark (60 questions: 20 forward / 20 reverse / 20 multi-hop)
# ---------------------------------------------------------------------------

def build_benchmark(chapters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    qs: list[dict[str, Any]] = []
    # 20 Forward: chapter/entity -> unique attribute
    forward_templates = [
        ("F01", 1, "Who was the director in charge of {location} during Chapter {n} ({title})?",
         lambda c: c["director"]),
        ("F02", 2, "What artifact code was assigned to the {artifact} in Chapter {n}?",
         lambda c: c["code"]),
        ("F03", 3, "Which protocol governed work on the {artifact} in {location}?",
         lambda c: c["protocol"]),
        ("F04", 4, "What was the defining measured value for the {artifact} in Chapter {n}?",
         lambda c: f"{c['metric']} {c['metric_unit']}"),
        ("F05", 5, "Which event marked the key milestone in Chapter {n} at {location}?",
         lambda c: c["event"]),
        ("F06", 6, "What primary material was used to build the {artifact} in {location}?",
         lambda c: c["material"]),
        ("F07", 7, "Which tool did the crew rely on when handling the {artifact} at {location}?",
         lambda c: c["tool"]),
        ("F08", 8, "In which sector of the Veridian Orbital Shipyard is {location} located?",
         lambda c: c["sector"]),
        ("F09", 9, "Who directed operations for the {artifact} recorded as code {code}?",
         lambda c: c["director"]),
        ("F10", 10, "What artifact was central to Chapter {n} ({title})?",
         lambda c: c["artifact"]),
        ("F11", 11, "What code identifies the {artifact} overseen by {director} in Chapter {n}?",
         lambda c: c["code"]),
        ("F12", 12, "Which protocol was followed during the {event} in Chapter {n}?",
         lambda c: c["protocol"]),
        ("F13", 13, "What location is the setting for Chapter {n} of the Veridian Archives?",
         lambda c: c["location"]),
        ("F14", 14, "What metric was recorded for the {artifact} under Director {director}?",
         lambda c: f"{c['metric']} {c['metric_unit']}"),
        ("F15", 15, "Which tool was paired with the {protocol} in Chapter {n} at {location}?",
         lambda c: c["tool"]),
        ("F16", 16, "What material was specified for the {artifact} bearing code {code}?",
         lambda c: c["material"]),
        ("F17", 17, "Who was responsible for the {event} at {location} in Chapter {n}?",
         lambda c: c["director"]),
        ("F18", 18, "What event is associated with code {code} in the Veridian chronicle?",
         lambda c: c["event"]),
        ("F19", 19, "Which sector housed the {artifact} during Chapter {n}?",
         lambda c: c["sector"]),
        ("F20", 20, "What was the official code for the artifact central to {title}?",
         lambda c: c["code"]),
    ]
    for qid, n, tmpl, answer_fn in forward_templates:
        c = chapters[n - 1]
        qs.append({
            "id": f"V50K-{qid}",
            "category": "forward",
            "chapter": n,
            "question": tmpl.format(**c),
            "answer": answer_fn(c),
        })

    # 20 Reverse: attribute/code/metric -> entity/chapter
    reverse_templates = [
        ("R01", 1, "Which chapter of the Veridian Archives features Director {director} as the station lead?",
         lambda c: f"Chapter {c['n']}: {c['title']}"),
        ("R02", 2, "The code {code} belongs to which artifact in the Veridian Orbital Shipyard?",
         lambda c: c["artifact"]),
        ("R03", 3, "Which location used the {protocol} as its governing procedure?",
         lambda c: c["location"]),
        ("R04", 4, "The measurement of {metric} {metric_unit} is recorded for which artifact?",
         lambda c: c["artifact"]),
        ("R05", 5, "The {event} took place at which Veridian location?",
         lambda c: c["location"]),
        ("R06", 6, "Which station's primary build material was {material}?",
         lambda c: c["location"]),
        ("R07", 7, "The {tool} was the trusted implement at which location?",
         lambda c: c["location"]),
        ("R08", 8, "Which chapter is set in the {sector} of Veridian Orbital Shipyard?",
         lambda c: f"Chapter {c['n']}: {c['title']}"),
        ("R09", 9, "Director {director} appears in which chapter number of the Veridian Archives?",
         lambda c: c["n"]),
        ("R10", 10, "The {artifact} is the central object of which chapter title?",
         lambda c: c["title"]),
        ("R11", 11, "Which director oversaw the station that used code {code}?",
         lambda c: c["director"]),
        ("R12", 12, "The {protocol} was the named procedure in which chapter?",
         lambda c: f"Chapter {c['n']}: {c['title']}"),
        ("R13", 13, "Which artifact was located at {location} in the chronicle?",
         lambda c: c["artifact"]),
        ("R14", 14, "The reading of {metric} {metric_unit} was overseen by which director?",
         lambda c: c["director"]),
        ("R15", 15, "Which artifact required the {tool} during its handling?",
         lambda c: c["artifact"]),
        ("R16", 16, "Code {code} corresponds to which Veridian location?",
         lambda c: c["location"]),
        ("R17", 17, "The {event} is recorded in which chapter number?",
         lambda c: c["n"]),
        ("R18", 18, "Which director was responsible for the station in the {sector}?",
         lambda c: c["director"]),
        ("R19", 19, "The {artifact} was built primarily from which material?",
         lambda c: c["material"]),
        ("R20", 20, "Which protocol name is tied to code {code} in the records?",
         lambda c: c["protocol"]),
    ]
    for qid, n, tmpl, answer_fn in reverse_templates:
        c = chapters[n - 1]
        qs.append({
            "id": f"V50K-{qid}",
            "category": "reverse",
            "chapter": n,
            "question": tmpl.format(**c),
            "answer": answer_fn(c),
        })

    # 20 Cross-chapter multi-hop: connect facts across 2+ chapters
    multi_hop_specs = [
        ("M01", (1, 2), "Which director oversaw the station whose code is {code_a}, and which director oversaw the station whose code is {code_b}?",
         lambda a, b: f"{a['director']} (code {a['code']}) and {b['director']} (code {b['code']})"),
        ("M02", (3, 4), "What are the two artifact codes recorded in Chapter {na} ({title_a}) and Chapter {nb} ({title_b})?",
         lambda a, b: f"{a['code']} and {b['code']}"),
        ("M03", (5, 6), "Which protocol governed the {artifact_a} and which protocol governed the {artifact_b}?",
         lambda a, b: f"{a['protocol']} for the {a['artifact']}; {b['protocol']} for the {b['artifact']}"),
        ("M04", (7, 8), "Name the locations where the {event_a} and the {event_b} took place.",
         lambda a, b: f"{a['location']} and {b['location']}"),
        ("M05", (9, 10), "Which directors were in charge during Chapter {na} and Chapter {nb} respectively?",
         lambda a, b: f"Chapter {a['n']}: {a['director']}; Chapter {b['n']}: {b['director']}"),
        ("M06", (11, 12), "What measured values were recorded for the {artifact_a} and the {artifact_b}?",
         lambda a, b: f"{a['artifact']}: {a['metric']} {a['metric_unit']}; {b['artifact']}: {b['metric']} {b['metric_unit']}"),
        ("M07", (13, 14), "Which tools were used at {location_a} and {location_b}?",
         lambda a, b: f"{a['location']}: {a['tool']}; {b['location']}: {b['tool']}"),
        ("M08", (15, 16), "What materials were used for the {artifact_a} (code {code_a}) and the {artifact_b} (code {code_b})?",
         lambda a, b: f"{a['artifact']}: {a['material']}; {b['artifact']}: {b['material']}"),
        ("M09", (17, 18), "Which events occurred in Chapter {na} and Chapter {nb}, and who directed each?",
         lambda a, b: f"Chapter {a['n']}: {a['event']} (Director {a['director']}); Chapter {b['n']}: {b['event']} (Director {b['director']})"),
        ("M10", (19, 20), "What sectors contain {location_a} and {location_b}?",
         lambda a, b: f"{a['location']}: {a['sector']}; {b['location']}: {b['sector']}"),
        ("M11", (1, 11), "Compare the codes of the {artifact_a} and the {artifact_b}: which code belongs to which artifact?",
         lambda a, b: f"{a['artifact']} uses {a['code']}; {b['artifact']} uses {b['code']}"),
        ("M12", (2, 12), "Which director led {location_a} and which director led {location_b}?",
         lambda a, b: f"{a['location']}: {a['director']}; {b['location']}: {b['director']}"),
        ("M13", (3, 13), "What are the defining events in Chapter {na} and Chapter {nb}?",
         lambda a, b: f"Chapter {a['n']}: {a['event']}; Chapter {b['n']}: {b['event']}"),
        ("M14", (4, 14), "Which protocols were used at {location_a} and at {location_b}?",
         lambda a, b: f"{a['location']}: {a['protocol']}; {b['location']}: {b['protocol']}"),
        ("M15", (5, 15), "Name the artifacts associated with code {code_a} and code {code_b}.",
         lambda a, b: f"{a['code']}: {a['artifact']}; {b['code']}: {b['artifact']}"),
        ("M16", (6, 16), "What are the recorded metric values for Chapter {na} and Chapter {nb}?",
         lambda a, b: f"Chapter {a['n']}: {a['metric']} {a['metric_unit']}; Chapter {b['n']}: {b['metric']} {b['metric_unit']}"),
        ("M17", (7, 17), "Which chapter featured the {event_a} and which featured the {event_b}?",
         lambda a, b: f"{a['event']}: Chapter {a['n']}; {b['event']}: Chapter {b['n']}"),
        ("M18", (8, 18), "Who directed the {artifact_a} in {location_a}, and who directed the {artifact_b} in {location_b}?",
         lambda a, b: f"{a['artifact']}: {a['director']}; {b['artifact']}: {b['director']}"),
        ("M19", (9, 19), "Which materials were specified for code {code_a} and code {code_b}?",
         lambda a, b: f"{a['code']} ({a['artifact']}): {a['material']}; {b['code']} ({b['artifact']}): {b['material']}"),
        ("M20", (10, 1), "Across Chapter {na} and Chapter {nb}, which two sectors are named and which two directors are responsible?",
         lambda a, b: f"Chapter {a['n']} ({a['sector']}): {a['director']}; Chapter {b['n']} ({b['sector']}): {b['director']}"),
    ]
    for qid, (na, nb), tmpl, answer_fn in multi_hop_specs:
        a, b = chapters[na - 1], chapters[nb - 1]
        question = tmpl.format(
            na=a["n"], nb=b["n"], title_a=a["title"], title_b=b["title"],
            code_a=a["code"], code_b=b["code"], artifact_a=a["artifact"], artifact_b=b["artifact"],
            location_a=a["location"], location_b=b["location"], event_a=a["event"], event_b=b["event"],
            director_a=a["director"], director_b=b["director"],
        )
        qs.append({
            "id": f"V50K-{qid}",
            "category": "multi_hop",
            "chapters": [na, nb],
            "question": question,
            "answer": answer_fn(a, b),
        })

    assert len(qs) == 60
    cats = {"forward": 0, "reverse": 0, "multi_hop": 0}
    for q in qs:
        cats[q["category"]] += 1
    assert cats == {"forward": 20, "reverse": 20, "multi_hop": 20}
    return qs

# ---------------------------------------------------------------------------
# Study deck (bidirectional, multi-angle, derived from chapter facts/prose)
# ---------------------------------------------------------------------------

def _card(prompt: str, completion: str, chapter: int, angle: str) -> dict[str, str]:
    return {
        "prompt": prompt.strip(),
        "completion": completion.strip(),
        "chapter": chapter,
        "angle": angle,
        "source": "veridian_chronicle",
    }


def build_study_deck(chapters: list[dict[str, Any]]) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    for c in chapters:
        n = c["n"]
        # Angle 1: director identity (forward/reverse)
        cards.append(_card(
            f"In the Veridian Orbital Shipyard chronicle, who led {c['location']} in the {c['sector']}?",
            f"Director {c['director']} led {c['location']} (Chapter {n}).", n, "director_forward"))
        cards.append(_card(
            f"Which Veridian station did Director {c['director']} oversee in Chapter {n}?",
            f"Director {c['director']} oversaw {c['location']} in the {c['sector']}.", n, "director_reverse"))

        # Angle 2: artifact-code (forward/reverse)
        cards.append(_card(
            f"What is the registry code of the {c['artifact']} at {c['location']}?",
            f"The {c['artifact']} is registered under code {c['code']}.", n, "code_forward"))
        cards.append(_card(
            f"In Veridian records, what artifact carries registry code {c['code']}?",
            f"Registry code {c['code']} identifies the {c['artifact']} at {c['location']}.", n, "code_reverse"))

        # Angle 3: protocol (forward/reverse)
        cards.append(_card(
            f"Name the operating procedure used for the {c['artifact']} in Chapter {n}.",
            f"The {c['artifact']} was governed by the {c['protocol']}.", n, "protocol_forward"))
        cards.append(_card(
            f"Where was the {c['protocol']} applied in the Veridian Shipyard chronicle?",
            f"The {c['protocol']} was applied at {c['location']} (Chapter {n}) for the {c['artifact']}.", n, "protocol_reverse"))

        # Angle 4: metric (forward/reverse)
        cards.append(_card(
            f"What operational measurement was recorded for the {c['artifact']} (code {c['code']})?",
            f"The {c['artifact']} recorded {c['metric']} {c['metric_unit']}.", n, "metric_forward"))
        cards.append(_card(
            f"Which Veridian artifact had a recorded value of {c['metric']} {c['metric_unit']}?",
            f"The {c['artifact']} at {c['location']} (code {c['code']}) recorded {c['metric']} {c['metric_unit']}.", n, "metric_reverse"))

        # Angle 5: event (forward/reverse)
        cards.append(_card(
            f"What milestone event occurred at {c['location']} in Chapter {n}?",
            f"Chapter {n} records the {c['event']} at {c['location']}.", n, "event_forward"))
        cards.append(_card(
            f"Where and when did the {c['event']} happen in the Veridian Archives?",
            f"The {c['event']} occurred at {c['location']} in Chapter {n} ({c['title']}).", n, "event_reverse"))

        # Angle 6: material + tool (forward/reverse)
        cards.append(_card(
            f"What material and tool were associated with the {c['artifact']} at {c['location']}?",
            f"The {c['artifact']} was built from {c['material']} and handled with the {c['tool']}.", n, "material_tool_forward"))
        cards.append(_card(
            f"Which artifact was made of {c['material']} and serviced using the {c['tool']}?",
            f"The {c['artifact']} at {c['location']} (Chapter {n}) used {c['material']} and the {c['tool']}.", n, "material_tool_reverse"))

        # Angle 7: sector/location (forward/reverse)
        cards.append(_card(
            f"Which sector contains {c['location']} in the Veridian Orbital Shipyard?",
            f"{c['location']} is in the {c['sector']} (Chapter {n}).", n, "sector_forward"))
        cards.append(_card(
            f"Which location in Chapter {n} belongs to the {c['sector']}?",
            f"The {c['sector']} contains {c['location']}, setting of Chapter {n} ({c['title']}).", n, "sector_reverse"))

        # Angle 8: owner+code combined (multi-angle, not same as held-out)
        cards.append(_card(
            f"Give the director and registry code for the {c['artifact']} in Chapter {n}.",
            f"Director {c['director']} oversaw the {c['artifact']}, registry code {c['code']}.", n, "owner_code"))
        cards.append(_card(
            f"Which chapter records code {c['code']} and who was its director?",
            f"Code {c['code']} appears in Chapter {n} ({c['title']}), directed by {c['director']}.", n, "code_owner_reverse"))

        # Angle 9: full chapter dossier anchor + reverse title/director lookup
        cards.append(_card(
            f"Summarize the complete Veridian Shipyard dossier for Chapter {n} ({c['title']}).",
            (
                f"Chapter {n} ({c['title']}) takes place at {c['location']} in the {c['sector']}, "
                f"led by Director {c['director']}. Its primary artifact is the {c['artifact']} "
                f"(code {c['code']}), built from {c['material']}, serviced with the {c['tool']}, "
                f"governed by the {c['protocol']}, recording {c['metric']} {c['metric_unit']}, "
                f"and defined by the {c['event']}."
            ),
            n,
            "chapter_dossier",
        ))
        cards.append(_card(
            f"What chapter title and primary artifact are linked to Director {c['director']}?",
            f"Director {c['director']} led Chapter {n}: {c['title']} at {c['location']}, overseeing the {c['artifact']} (code {c['code']}).",
            n,
            "director_dossier_reverse",
        ))

    # Angle 10: cross-chapter multi-hop bridge cards (using offset +3, disjoint from held-out benchmark pairs)
    for idx, a in enumerate(chapters):
        b = chapters[(idx + 3) % len(chapters)]
        cards.append(_card(
            f"Bridge Veridian Chapter {a['n']} and Chapter {b['n']}: list each station's director and artifact code.",
            f"Chapter {a['n']} ({a['location']}): Director {a['director']}, code {a['code']} ({a['artifact']}). "
            f"Chapter {b['n']} ({b['location']}): Director {b['director']}, code {b['code']} ({b['artifact']}).",
            a["n"],
            "cross_chapter_bridge_dir_code",
        ))
        cards.append(_card(
            f"Compare the protocols and milestone events of {a['location']} and {b['location']}.",
            f"{a['location']} (Chapter {a['n']}) used {a['protocol']} during the {a['event']}; "
            f"{b['location']} (Chapter {b['n']}) used {b['protocol']} during the {b['event']}.",
            a["n"],
            "cross_chapter_bridge_proto_event",
        ))

    # Deduplicate by normalized prompt
    seen: set[str] = set()
    uniq: list[dict[str, str]] = []
    for card in cards:
        key = normalize_text(card["prompt"])
        if not key or key in seen:
            continue
        seen.add(key)
        uniq.append(card)
    return uniq

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the 50k+ word Veridian unseen book + bench + study deck.")
    p.add_argument("--out-book", default="/tmp/veridian_50k_book.md", help="Output markdown book path")
    p.add_argument("--out-bench", default="benchmarks/veridian_50k_bench.json", help="Output held-out benchmark JSON path")
    p.add_argument("--out-deck", default="benchmarks/veridian_50k_study_deck.jsonl", help="Output study deck JSONL path")
    p.add_argument("--dry-run", action="store_true", help="Build and validate in memory; do not write files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    chapters = build_book_chapters()
    book_md = render_book_markdown(chapters)
    word_count = len(book_md.split())
    if word_count < 50000:
        raise SystemExit(f"FAIL: book word_count={word_count} < 50000")

    bench_questions = build_benchmark(chapters)
    # Validate benchmark structure
    cats = {"forward": 0, "reverse": 0, "multi_hop": 0}
    for q in bench_questions:
        cats[q["category"]] = cats.get(q["category"], 0) + 1
    if cats != {"forward": 20, "reverse": 20, "multi_hop": 20}:
        raise SystemExit(f"FAIL: benchmark category counts wrong: {cats}")
    if len(bench_questions) != 60:
        raise SystemExit(f"FAIL: expected 60 questions, got {len(bench_questions)}")

    deck = build_study_deck(chapters)
    # Anti-leak: deck must have ZERO overlap with held-out questions
    leak_filter = AntiLeakFilter([q["question"] for q in bench_questions])
    kept, filtered = leak_filter.filter_cards(deck)
    if filtered != 0:
        # show reasons for debugging
        reasons = []
        for card in deck:
            r = leak_filter.leak_reason(card["prompt"], card["completion"])
            if r:
                reasons.append((r, card["prompt"][:120]))
        raise SystemExit(f"FAIL: deck leaked {filtered} cards against held-out bench: {reasons[:5]}")
    deck = kept

    # Also verify deck covers underlying facts (sanity: every chapter has >=8 cards)
    from collections import Counter
    per_ch = Counter(c["chapter"] for c in deck)
    missing = [c["n"] for c in chapters if per_ch.get(c["n"], 0) < 8]
    if missing:
        raise SystemExit(f"FAIL: chapters missing deck coverage: {missing}")

    bench_payload = {
        "name": "veridian_50k_unseen_book_bench",
        "version": "1.0",
        "book_title": "The Archives of Veridian Orbital Shipyard",
        "word_count": word_count,
        "chapter_count": len(chapters),
        "question_count": len(bench_questions),
        "categories": cats,
        "questions": bench_questions,
    }

    report = {
        "word_count": word_count,
        "chapters": len(chapters),
        "bench_questions": len(bench_questions),
        "categories": cats,
        "deck_cards": len(deck),
        "leak_filtered": filtered,
        "per_chapter_words": {c["n"]: c["word_count"] for c in chapters},
    }

    if args.dry_run:
        print(json.dumps(report, indent=2))
        print("DRY RUN OK")
        return

    out_book = Path(args.out_book)
    out_bench = Path(args.out_bench)
    out_deck = Path(args.out_deck)
    out_book.parent.mkdir(parents=True, exist_ok=True)
    out_bench.parent.mkdir(parents=True, exist_ok=True)
    out_deck.parent.mkdir(parents=True, exist_ok=True)

    out_book.write_text(book_md, encoding="utf-8")
    out_bench.write_text(json.dumps(bench_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with out_deck.open("w", encoding="utf-8") as f:
        for card in deck:
            f.write(json.dumps(card, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2))
    print(f"Wrote book:  {out_book}")
    print(f"Wrote bench: {out_bench}")
    print(f"Wrote deck:  {out_deck}")


if __name__ == "__main__":
    main()
