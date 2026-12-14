"""Deterministic artificial sections. No source measurements."""

import numpy as np


def example():
    sections = []
    edges = []
    for i in range(4):
        for j in range(2):
            w = f"example-{i}"
            key = f"{w}-{j}"
            phi = 15 + 47 * i + 23 * j
            az = np.radians(phi)
            dip = np.radians(5 + i + j)
            n = np.array(
                [-np.sin(dip) * np.sin(az), -np.sin(dip) * np.cos(az), np.cos(dip)]
            )
            inc = 0.011 + 0.002 * j
            angle = az + 0.7
            t = np.array(
                [np.sin(inc) * np.sin(angle), np.sin(inc) * np.cos(angle), np.cos(inc)]
            )
            ei = np.array(
                [np.cos(inc) * np.sin(angle), np.cos(inc) * np.cos(angle), -np.sin(inc)]
            )
            ea = np.array([np.cos(angle), -np.sin(angle), 0.0])
            length = 75.0 + 12 * j
            load = 45.0 + 5 * i
            k1 = -0.00007 * (1 + 0.04 * i)
            k2 = 0.00004 * (1 + j)
            target = t[:2] * length + 0.5 * length**2 * (k1 * ei[:2] + k2 * ea[:2])
            sections.append(
                dict(
                    well=w,
                    interval_id=key,
                    initial_tangent=t.tolist(),
                    length_m=length,
                    normal=n.tolist(),
                    dip_deg=float(np.degrees(dip)),
                    down_dip_azimuth_deg=phi,
                    true_EN_m=target.tolist(),
                    profiles=[dict(lo=0.0, hi=length, wob=load, rpm=65.0)],
                )
            )
            edges.append(
                dict(
                    well=w,
                    interval_id=key,
                    ds=length,
                    t=t.tolist(),
                    normal=n.tolist(),
                    ei=ei.tolist(),
                    ea=ea.tolist(),
                    ki=k1,
                    ka=k2,
                    wob=load,
                    rpm=65.0,
                )
            )
    return dict(sections=sections, edges=edges)
