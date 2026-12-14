"""Render the Paper 2 candidate supplement from the historical-well archive."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "output" / "knowledge_discovery"
LEDGERS = RESEARCH / "research_20261202_pre_spud_exit" / "internal"
OUTPUT = RESEARCH / "figure_cretaceous_log_drift_20261205"

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from publication_wells import field_codes
INK = "#20333d"
FILLS = ("#ddecf0", "#f3e6d2")
CONTACTS = ("#658089", "#35474c", "#658089")
TRACKS = (("GR", "#21465a", (25, 160), (50, 125)),
          ("Sonic", "#6d485b", (48, 151), (70, 130)))
BS = r"$\mathregular{K_1bs}$"
KP = r"$\mathregular{K_1kp}$"


def read_ledger(name):
    return json.loads((LEDGERS / f"{name}.json").read_text(encoding="utf-8-sig"))


def load_tracks(record):
    path = ROOT / record["curve"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["curve_sha256"]:
        raise ValueError(f"Archive log checksum changed: {path.name}")
    with path.open(encoding="utf-8-sig") as stream:
        header = [next(stream) for _ in range(7)][-1].split()
    data = np.loadtxt(path, skiprows=7, usecols=(0, header.index("GR"),
                                                 header.index(record["channel"])))
    depth = data[:, 0]
    tops = record["exact_contacts_m"]
    tracks = []
    for key, values in zip(("GR", "DT"), data[:, 1:].T):
        x_all, y_all = [], []
        for unit, (top, base) in enumerate(zip(tops, tops[1:])):
            in_unit = (depth >= top) & (depth < base) & np.isfinite(values) & (values > 0)
            archive_stats = record["medians"][key]
            np.testing.assert_equal(in_unit.sum(), archive_stats["counts"][unit])
            np.testing.assert_allclose(np.median(values[in_unit]), archive_stats["medians"][unit])
            bins = np.arange(top, base)
            indices = np.searchsorted(depth[in_unit], np.r_[bins, base])
            valid_values = values[in_unit]
            medians = [np.median(valid_values[a:b]) if a < b else np.nan
                       for a, b in zip(indices, indices[1:])]
            x_all.extend([*medians, np.nan])
            y_all.extend([*(bins + 0.5), np.nan])
        tracks.append((np.asarray(x_all), np.asarray(y_all)))
    return tracks


def load_wells():
    logs = read_ledger("cretaceous_time_fraction_20261204")["curves"]
    contacts = read_ledger("exact_cretaceous_diary_expansion_20261203")
    survey_wells = read_ledger("cretaceous_full_unit_confirmation_20261203")["observations"]
    survey_wells.update(contacts["added_with_raw_direction"])
    if len(logs) != 5 or set(logs) != set(survey_wells):
        raise ValueError("The frozen five-well plotting cohort has changed")

    wells = []
    codes = field_codes(logs)
    for well in sorted(logs, key=codes.get):
        record = logs[well]
        depths = record["exact_contacts_m"]
        np.testing.assert_array_equal(depths, contacts["complete_diary_triples"][well]["depths"])
        rates = {}
        for filename, survey in survey_wells[well]["vectors"].items():
            if survey["values"] is None:
                continue
            source = "Multishot" if "/多点/" in filename else "Electrical"
            values = survey["values"]
            pair = np.linalg.norm(values["EN_m"], axis=1) / np.diff(depths) * 1000
            np.testing.assert_allclose(pair, values["net_rate_mm_per_m"])
            if source in rates:
                np.testing.assert_allclose(rates[source], pair)
            rates[source] = pair
        if "Electrical" not in rates:
            raise ValueError(f"Missing paired electrical-survey rates for {well}")
        log_contrasts = np.diff([record["medians"][key]["medians"] for key in ("GR", "DT")]).ravel()
        wells.append((codes[well], depths, load_tracks(record), log_contrasts, rates))
    return wells


def draw(wells):
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 9, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#b4bfc2", "axes.linewidth": 0.6,
        "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(144 / 25.4, 139 / 25.4))
    fig.text(0.097, 0.969, "(a) Lower Cretaceous well correlation", fontsize=11, weight="bold")
    fig.legend(handles=[Patch(facecolor=FILLS[0], label=f"Bashijiqike Fm. ({BS})"),
                        Patch(facecolor=FILLS[1], label=f"Kapushaliang Gp. ({KP})"),
                        Line2D([], [], color=CONTACTS[1], dashes=(2.2, 2),
                               lw=0.8, label="Correlated contacts")],
               loc="center left", bbox_to_anchor=(0.096, 0.933), frameon=False,
               borderaxespad=0, ncol=3, handlelength=1.4, columnspacing=1.2, fontsize=8)

    x_left, x_right, well_gap = 0.110, 0.975, 0.025
    logs_bottom, logs_top, header_bottom = 0.447, 0.902, 0.817
    depth_top, depth_base = 3800, 5225
    well_width = (x_right - x_left - 4 * well_gap) / 5
    track_width = well_width / 2
    step = well_width + well_gap
    background = fig.add_axes([x_left, logs_bottom, x_right - x_left, header_bottom - logs_bottom])
    background.set_xlim(x_left, x_right)
    background.set_ylim(depth_base, depth_top)
    background.set_axis_off()

    for i, (label, depths, tracks, _, _) in enumerate(wells):
        left = x_left + i * step
        center = left + well_width / 2
        fig.text(center, logs_top - 0.008, label, ha="center", va="top",
                 fontsize=9, weight="bold")
        footage = np.diff(depths).astype(int)
        fig.text(center, logs_bottom - 0.015, f"{footage[0]} / {footage[1]}",
                 ha="center", va="top", fontsize=7.8)
        if i < len(wells) - 1:
            for contact, following, color in zip(depths, wells[i + 1][1], CONTACTS):
                background.plot([left + well_width, left + step], [contact, following],
                                color=color, dashes=(2.0, 1.7), lw=0.8)

        for j, ((x, y), (name, line_color, scale, ticks)) in enumerate(zip(tracks, TRACKS)):
            track_left = left + j * track_width
            ax = fig.add_axes([track_left, logs_bottom, track_width, header_bottom - logs_bottom])
            ax.set(xlim=scale, ylim=(depth_base, depth_top))
            for k, (top, base) in enumerate(zip(depths, depths[1:])):
                ax.axhspan(top, base, facecolor=FILLS[k], zorder=0)
            ax.set_yticks(np.arange(3800, 5201, 200))
            ax.grid(axis="y", color="#7e929e", lw=0.45, alpha=0.32)
            ax.set_axisbelow(True)
            within_scale = (x >= scale[0]) & (x <= scale[1])
            ax.plot(np.where(within_scale, x, np.nan), y, color=line_color, lw=0.53, zorder=3)
            for outside, edge, marker in ((x < scale[0], scale[0], "<"),
                                          (x > scale[1], scale[1], ">")):
                if outside.any():
                    ax.plot(np.full(outside.sum(), edge), y[outside], color=line_color,
                            marker=marker, ms=2.75, ls="None", clip_on=False, zorder=5)
            for depth, color in zip(depths, CONTACTS):
                ax.axhline(depth, color=color, lw=0.8, zorder=4)
            ax.spines["bottom"].set_visible(False)
            ax.set_xticks(ticks)
            ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False,
                           length=2, pad=1.5, labelsize=7)
            ax.tick_params(axis="y", left=i == 0 and j == 0, labelleft=i == 0 and j == 0,
                           length=2, pad=3, labelsize=8)
            fig.text(track_left + track_width / 2, header_bottom + 0.036, name, ha="center",
                     va="center", color=line_color, fontsize=8)
            if i == 0 and j == 0:
                ax.set_ylabel("Measured depth (m)", labelpad=5)

    fig.text((x_left + x_right) / 2, 0.392, f"Drilled footage (m): {BS} / {KP}",
             ha="center", fontsize=8)
    fig.text(0.097, 0.349, "(b) Change in median log response", fontsize=10, weight="bold")
    fig.text(0.642, 0.349, "(c) Change in net drift rate", fontsize=10, weight="bold")
    panel_bottom, panel_height = 0.143, 0.152
    ranges = ((-2, 24), (-11, 2), (-5.5, 1.4))
    ticks = ((0, 10, 20), (-10, -5, 0), (-5, -3, -1, 0, 1))
    headers = ("GR", "Sonic", "Displacement per drilled metre")
    axes = [fig.add_axes([left, panel_bottom, width, panel_height])
            for left, width in ((0.110, 0.224), (0.363, 0.224), (0.642, 0.333))]
    for j, (ax, scale, tick, title) in enumerate(zip(axes, ranges, ticks, headers)):
        ax.set(xlim=scale, ylim=(4.55, -0.55), xticks=tick, yticks=range(len(wells)))
        ax.set_yticklabels([well[0] for well in wells] if j == 0 else [])
        ax.set_title(title, fontsize=8.5, pad=4)
        ax.grid(axis="y", color="#d1d8dc", lw=0.48)
        ax.set_axisbelow(True)
        ax.axvline(0, color="#7e929e", lw=0.85, dashes=(2.3, 2.0))
        ax.tick_params(length=2, pad=2.5, labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)

    for i, (_, _, _, log_contrasts, rates) in enumerate(wells):
        for j, delta in enumerate(log_contrasts):
            axes[j].scatter(delta, i, color=TRACKS[j][1], marker="o", s=17, zorder=4)
        for source, pair in rates.items():
            multi = source == "Multishot"
            axes[2].scatter(pair[1] - pair[0], i + (0.16 if multi else -0.16),
                            edgecolors=INK, facecolors="white" if multi else INK,
                            marker="D" if multi else "o", s=16, linewidths=0.85, zorder=4)

    fig.text(0.349, 0.092, f"{KP} − {BS} (archived log units)", ha="center", fontsize=8)
    fig.text(0.808, 0.092, f"{KP} − {BS} (mm/m)", ha="center", fontsize=8)
    fig.legend(handles=[Line2D([], [], color=INK, marker="o", ls="None", ms=4.1,
                              label="Electrical"),
                        Line2D([], [], color=INK, marker="D", mfc="white", ls="None", ms=3.8,
                              label="Multishot")],
               loc="center", bbox_to_anchor=(0.808, 0.039), borderaxespad=0,
               frameon=False, ncol=2, handlelength=0.9, columnspacing=0.9, fontsize=8)
    return fig


if __name__ == "__main__":
    figure = draw(load_wells())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / "Fig_S9_cretaceous_log_drift.pdf")
    figure.savefig(OUTPUT / "Fig_S9_cretaceous_log_drift.png", dpi=450)
