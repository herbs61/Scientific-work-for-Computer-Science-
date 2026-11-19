#!/usr/bin/env python3
"""
Experimental evaluation of exact shortest-path algorithms on the Accra (Ghana)
road network, implemented in pure Python.

Algorithms compared
-------------------
  dijkstra        heap-based Dijkstra, early exit at target
  astar           A* with an admissible Euclidean heuristic (projected metres)
  bidirectional   bidirectional Dijkstra
  alt             A* + Landmarks + Triangle inequality (Goldberg & Harrelson)
  ch              Contraction Hierarchies (Geisberger et al.)
  nx_dijkstra     NetworkX single_source_dijkstra  (library baseline, sub-sampled)
  nx_astar        NetworkX astar_path              (library baseline, sub-sampled)
  nx_bidir        NetworkX bidirectional_dijkstra  (library baseline, sub-sampled)

Metrics: query time, settled nodes, preprocessing time (and optional memory),
correctness vs. the Dijkstra reference (distance AND path-cost check).

Usage
-----
  # real experiment (needs internet the first time; graph is then cached).
  # Overpass mirrors are tried first. If they are overloaded, Accra is read
  # from the Geofabrik Ghana extract instead.
  python accra_sp_benchmark.py --place "Accra, Ghana" --n-queries 300

  # offline smoke test on a synthetic road-like graph
  python accra_sp_benchmark.py --synthetic 40 --n-queries 60 --out results_test
"""
import argparse
import gc
import heapq
import json
import math
import os
import random
import time
import tracemalloc

import numpy as np
import pandas as pd
import networkx as nx

INF = float("inf")
heappush, heappop = heapq.heappush, heapq.heappop


# =============================================================================
# 1. GRAPH CONSTRUCTION
# =============================================================================
class RoadGraph:
    """Compact directed graph: integer node ids, min-weight parallel edges."""

    def __init__(self, xs, ys, edges, name=""):
        self.name = name
        self.n = len(xs)
        self.xs = [float(v) for v in xs]
        self.ys = [float(v) for v in ys]
        self.w = edges                       # dict (u, v) -> weight
        self.out = [[] for _ in range(self.n)]
        self.inn = [[] for _ in range(self.n)]
        for (u, v), w in edges.items():
            self.out[u].append((v, w))
            self.inn[v].append((u, w))
        # Admissible & consistent Euclidean heuristic scale:
        # min over edges of weight / straight-line length.
        ratios = []
        for (u, v), w in edges.items():
            d = math.hypot(self.xs[u] - self.xs[v], self.ys[u] - self.ys[v])
            if d > 1e-9:
                ratios.append(w / d)
        self.hscale = min(ratios) if ratios else 0.0
        self.osm_ids = None
        self.idx = None

    @property
    def m(self):
        return len(self.w)

    def euclid(self, a, b):
        return math.hypot(self.xs[a] - self.xs[b], self.ys[a] - self.ys[b])

    def path_cost(self, path):
        try:
            return sum(self.w[(a, b)] for a, b in zip(path, path[1:]))
        except KeyError:
            return INF

    @classmethod
    def from_osmnx(cls, G, weight):
        nodes = list(G.nodes)
        idx = {n: i for i, n in enumerate(nodes)}
        xs = [G.nodes[n]["x"] for n in nodes]
        ys = [G.nodes[n]["y"] for n in nodes]
        best = {}
        for u, v, d in G.edges(data=True):
            if u == v:
                continue
            w = d.get(weight)
            if w is None:
                continue
            key = (idx[u], idx[v])
            w = float(w)
            if key not in best or w < best[key]:
                best[key] = w
        g = cls(xs, ys, best, name=f"osm_{weight}")
        g.osm_ids, g.idx = nodes, idx
        return g

    def to_networkx(self):
        H = nx.DiGraph()
        H.add_nodes_from(range(self.n))
        H.add_weighted_edges_from((u, v, w) for (u, v), w in self.w.items())
        return H


# Public Overpass instances. The main server (overpass-api.de) often answers
# 502 when its queue is full, and OSMnx does not retry that status.
OVERPASS_ENDPOINTS = (
    "https://overpass.private.coffee/api",
    "https://z.overpass-api.de/api",
    "https://lz4.overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
)
GEOFABRIK_GHANA_PBF = "https://download.geofabrik.de/africa/ghana-latest.osm.pbf"
# Rough Ghana extent, used only to decide whether the country extract applies.
_GHANA_BOUNDS = (-3.5, 4.5, 1.5, 11.3)  # min lon, min lat, max lon, max lat
_OSM_USER_AGENT = "accra-sp-benchmark/1.0 (academic shortest-path study)"
_EXCLUDED_DRIVE_HIGHWAYS = {
    "abandoned", "bridleway", "bus_guideway", "construction", "corridor",
    "cycleway", "elevator", "escalator", "footway", "no", "path", "pedestrian",
    "planned", "platform", "proposed", "raceway", "razed", "rest_area",
    "service", "services", "steps", "track",
}
_EXCLUDED_DRIVE_SERVICES = {
    "alley", "driveway", "emergency_access", "parking", "parking_aisle", "private",
}


class OverpassUnavailable(RuntimeError):
    """Every configured Overpass instance failed or refused the query."""


def _configure_osmnx(ox):
    ox.settings.use_cache = True
    ox.settings.requests_timeout = 180
    ox.settings.http_user_agent = _OSM_USER_AGENT
    ox.settings.http_referer = "accra-sp-benchmark"


def _is_transient_download_error(exc):
    import requests
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("429", "502", "503", "504", "timeout", "at capacity", "gateway"))


def _overpass_reachable(url):
    """True when the instance answers its status page instead of a capacity error."""
    import requests
    try:
        response = requests.get(
            url.rstrip("/") + "/status",
            headers={"User-Agent": _OSM_USER_AGENT},
            timeout=(5, 8),
        )
    except requests.RequestException:
        return False
    if response.status_code != 200:
        return False
    body = response.text.lstrip()
    if body.startswith(("<", "#")) or "at capacity" in body.lower() or "bad gateway" in body.lower():
        return False
    return "Connected as" in body or "slot" in body.lower()


def _reachable_overpass_endpoints():
    from concurrent.futures import ThreadPoolExecutor, as_completed
    reachable = set()
    with ThreadPoolExecutor(max_workers=len(OVERPASS_ENDPOINTS)) as pool:
        futures = {pool.submit(_overpass_reachable, url): url for url in OVERPASS_ENDPOINTS}
        for future in as_completed(futures):
            url = futures[future]
            try:
                if future.result():
                    reachable.add(url)
            except Exception:
                pass
    return [url for url in OVERPASS_ENDPOINTS if url in reachable]


def _overpass_call(ox, label, fn):
    """Run an OSMnx download, moving to the next mirror after a capacity error."""
    import requests
    from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError

    _configure_osmnx(ox)
    endpoints = _reachable_overpass_endpoints()
    if not endpoints:
        raise OverpassUnavailable(
            "No Overpass instance is accepting queries (the public servers are "
            "at capacity or not responding)."
        )
    errors = []
    for url in endpoints:
        ox.settings.overpass_url = url
        delay = 5
        for attempt in range(1, 4):
            try:
                print(f"{label}: {url} (attempt {attempt})")
                return fn()
            except (ResponseStatusCodeError, InsufficientResponseError, requests.RequestException) as exc:
                if not _is_transient_download_error(exc):
                    raise
                errors.append(f"{url} attempt {attempt}: {exc.__class__.__name__}")
                print(f"{label} failed at {url} ({exc.__class__.__name__}). Waiting {delay}s.")
                time.sleep(delay)
                delay *= 2
    raise OverpassUnavailable("Overpass refused the query on every reachable mirror:\n" + "\n".join(errors))


def _is_drivable_way(tags):
    """Match OSMnx network_type='drive' closely enough for a local extract."""
    highway = tags.get("highway", "")
    if not highway or highway in _EXCLUDED_DRIVE_HIGHWAYS:
        return False
    if tags.get("area") == "yes" or tags.get("access") == "private":
        return False
    if tags.get("motor_vehicle") == "no" or tags.get("motorcar") == "no":
        return False
    if tags.get("service") in _EXCLUDED_DRIVE_SERVICES:
        return False
    return True


def _download_file(url, dest):
    import requests
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    partial = dest + ".part"
    print(f"Downloading {url}")
    with requests.get(url, stream=True, headers={"User-Agent": _OSM_USER_AGENT}, timeout=(15, 120)) as response:
        response.raise_for_status()
        expected = int(response.headers.get("Content-Length") or 0)
        written = 0
        with open(partial, "wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if expected:
                    print(f"  {written / 1e6:.0f} / {expected / 1e6:.0f} MB", end="\r")
    if expected and written != expected:
        os.remove(partial)
        raise RuntimeError(f"Download of {url} stopped at {written} of {expected} bytes.")
    os.replace(partial, dest)
    print(f"\nSaved {dest} ({written / 1e6:.1f} MB)")


def _write_osm_xml(path, nodes, ways):
    from xml.sax.saxutils import quoteattr
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        handle.write('<osm version="0.6" generator="accra-sp-benchmark">\n')
        for node_id in sorted(nodes):
            lat, lon = nodes[node_id]
            handle.write(f'  <node id="{node_id}" lat="{lat:.7f}" lon="{lon:.7f}"/>\n')
        for way_id, tags, refs in sorted(ways, key=lambda item: item[0]):
            handle.write(f'  <way id="{way_id}">\n')
            for ref in refs:
                handle.write(f'    <nd ref="{ref}"/>\n')
            for key, value in tags.items():
                handle.write(f"    <tag k={quoteattr(str(key))} v={quoteattr(str(value))}/>\n")
            handle.write("  </way>\n")
        handle.write("</osm>\n")


def _graph_from_geofabrik(ox, place):
    """Build the drivable network from the Ghana PBF when Overpass is down."""
    import osmium
    from shapely.geometry import LineString
    from shapely.prepared import prep

    polygon = ox.geocode_to_gdf(place).union_all()
    minx, miny, maxx, maxy = polygon.bounds
    west, south, east, north = _GHANA_BOUNDS
    if not (west <= minx and maxx <= east and south <= miny and maxy <= north):
        raise RuntimeError(
            f"{place!r} is outside the Ghana extract, and every Overpass mirror "
            "is unavailable. Wait and run the command again."
        )

    os.makedirs("cache", exist_ok=True)
    pbf_path = os.path.join("cache", "ghana-latest.osm.pbf")
    if not (os.path.exists(pbf_path) and os.path.getsize(pbf_path) > 1_000_000):
        _download_file(GEOFABRIK_GHANA_PBF, pbf_path)

    class _Extractor(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.prepared = prep(polygon)
            self.nodes = {}
            self.ways = []

        def way(self, w):
            tags = {tag.k: tag.v for tag in w.tags}
            if not _is_drivable_way(tags):
                return
            coords = []
            try:
                for node in w.nodes:
                    if not node.location.valid():
                        return
                    coords.append((node.ref, node.lon, node.lat))
            except osmium.InvalidLocationError:
                return
            if len(coords) < 2:
                return
            lons = [lon for _, lon, _ in coords]
            lats = [lat for _, _, lat in coords]
            if max(lons) < minx or min(lons) > maxx or max(lats) < miny or min(lats) > maxy:
                return
            if not self.prepared.intersects(LineString([(lon, lat) for _, lon, lat in coords])):
                return
            refs = []
            for ref, lon, lat in coords:
                self.nodes[ref] = (lat, lon)
                refs.append(ref)
            self.ways.append((w.id, tags, refs))

    print("Reading the Ghana extract for drivable roads in the study area. This can take a few minutes.")
    extractor = _Extractor()
    extractor.apply_file(pbf_path, locations=True)
    if not extractor.ways:
        raise RuntimeError(f"The Ghana extract contains no drivable roads for {place!r}.")
    print(f"Extracted {len(extractor.ways):,} ways and {len(extractor.nodes):,} nodes")

    xml_path = os.path.join("cache", "place_drive.osm")
    _write_osm_xml(xml_path, extractor.nodes, extractor.ways)
    G = ox.graph_from_xml(xml_path, simplify=True, retain_all=True)
    G = ox.truncate.truncate_graph_polygon(G, polygon)
    os.remove(xml_path)
    return G


def _finalize_road_graph(ox, G):
    G = ox.truncate.largest_component(G, strongly=True)   # routable core
    G = ox.add_edge_speeds(G)                               # km/h (imputed by highway type)
    G = ox.add_edge_travel_times(G)                         # seconds
    G = ox.project_graph(G)                                 # UTM metres
    return G


def build_accra_graph(place, cache):
    """Download, clean, project and cache the drivable OSM network."""
    import osmnx as ox
    if os.path.exists(cache):
        return ox.load_graphml(cache)
    try:
        G = _overpass_call(ox, "Road network", lambda: ox.graph_from_place(place, network_type="drive"))
    except OverpassUnavailable as exc:
        print(exc)
        print("Falling back to the Geofabrik Ghana road extract.")
        G = _graph_from_geofabrik(ox, place)
    G = _finalize_road_graph(ox, G)
    ox.save_graphml(G, cache)
    return G


def network_descriptives(G, out_dir):
    import math
    lengths = [d["length"] for _, _, d in G.edges(data=True) if "length" in d]
    straight = [math.hypot(G.nodes[u]["x"] - G.nodes[v]["x"],
                           G.nodes[u]["y"] - G.nodes[v]["y"]) for u, v in G.edges()]
    stats = {"n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
             "total_length_km": sum(lengths) / 1e3,
             "mean_edge_length_m": sum(lengths) / len(lengths),
             "mean_degree": 2 * G.number_of_edges() / G.number_of_nodes(),
             "circuity": sum(lengths) / sum(straight)}
    with open(os.path.join(out_dir, "network_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def build_synthetic(side, seed=0):
    """Road-like grid with jittered coordinates, some removed links, a few
    one-way streets, and a faster 'arterial' every 8th row/column."""
    rng = random.Random(seed)
    idx = lambda r, c: r * side + c
    xs, ys = [], []
    for r in range(side):
        for c in range(side):
            xs.append(c * 150 + rng.uniform(-40, 40))
            ys.append(r * 150 + rng.uniform(-40, 40))
    edges_len, edges_time = {}, {}

    def add(a, b, oneway):
        d = math.hypot(xs[a] - xs[b], ys[a] - ys[b]) * rng.uniform(1.0, 1.25)
        fast = (a // side) % 8 == 0 or (a % side) % 8 == 0
        speed = 16.7 if fast else rng.choice([5.5, 8.3, 11.1])
        for (u, v) in ([(a, b)] if oneway else [(a, b), (b, a)]):
            edges_len[(u, v)] = d
            edges_time[(u, v)] = d / speed

    for r in range(side):
        for c in range(side):
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < side and cc < side and rng.random() > 0.08:
                    add(idx(r, c), idx(rr, cc), oneway=rng.random() < 0.05)
    g_len = RoadGraph(xs, ys, edges_len, "synthetic_length")
    g_time = RoadGraph(xs, ys, edges_time, "synthetic_time")
    # keep largest strongly connected component
    H = g_len.to_networkx()
    comp = max(nx.strongly_connected_components(H), key=len)
    keep = sorted(comp)
    remap = {o: i for i, o in enumerate(keep)}
    out = {}
    for name, ed in (("length", edges_len), ("travel_time", edges_time)):
        e2 = {(remap[u], remap[v]): w for (u, v), w in ed.items()
              if u in remap and v in remap}
        out[name] = RoadGraph([xs[o] for o in keep], [ys[o] for o in keep], e2, f"synthetic_{name}")
    return out


# =============================================================================
# 2. ALGORITHMS  (each returns (distance, path, settled_nodes))
# =============================================================================
def _trace(prev, s, t):
    path, x = [t], t
    while x != s:
        x = prev[x]
        path.append(x)
    path.reverse()
    return path


def dijkstra(g, s, t):
    dist, prev, done = {s: 0.0}, {}, set()
    pq, settled = [(0.0, s)], 0
    out = g.out
    while pq:
        d, u = heappop(pq)
        if u in done:
            continue
        done.add(u)
        settled += 1
        if u == t:
            return d, _trace(prev, s, t), settled
        for v, w in out[u]:
            nd = d + w
            if nd < dist.get(v, INF):
                dist[v] = nd
                prev[v] = u
                heappush(pq, (nd, v))
    return INF, None, settled


def astar_generic(g, s, t, h):
    dist, prev, closed = {s: 0.0}, {}, set()
    pq, settled = [(h(s), 0.0, s)], 0
    out = g.out
    while pq:
        _, d, u = heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        settled += 1
        if u == t:
            return d, _trace(prev, s, t), settled
        for v, w in out[u]:
            nd = d + w
            if nd < dist.get(v, INF):
                dist[v] = nd
                prev[v] = u
                heappush(pq, (nd + h(v), nd, v))
    return INF, None, settled


def astar(g, s, t):
    xs, ys, hs = g.xs, g.ys, g.hscale
    tx, ty = xs[t], ys[t]
    hyp = math.hypot
    return astar_generic(g, s, t, lambda v: hs * hyp(xs[v] - tx, ys[v] - ty))


def bidirectional(g, s, t):
    if s == t:
        return 0.0, [s], 1
    dF, dB, prF, prB = {s: 0.0}, {t: 0.0}, {}, {}
    pF, pB = [(0.0, s)], [(0.0, t)]
    doneF, doneB = set(), set()
    mu, meet, settled = INF, None, 0
    while pF and pB:
        if pF[0][0] + pB[0][0] >= mu:
            break
        if pF[0][0] <= pB[0][0]:
            d, u = heappop(pF)
            if u in doneF:
                continue
            doneF.add(u)
            settled += 1
            for v, w in g.out[u]:
                nd = d + w
                if nd < dF.get(v, INF):
                    dF[v] = nd
                    prF[v] = u
                    heappush(pF, (nd, v))
                    if v in dB and nd + dB[v] < mu:
                        mu, meet = nd + dB[v], v
        else:
            d, u = heappop(pB)
            if u in doneB:
                continue
            doneB.add(u)
            settled += 1
            for v, w in g.inn[u]:
                nd = d + w
                if nd < dB.get(v, INF):
                    dB[v] = nd
                    prB[v] = u
                    heappush(pB, (nd, v))
                    if v in dF and nd + dF[v] < mu:
                        mu, meet = nd + dF[v], v
    if meet is None:
        return INF, None, settled
    left = _trace(prF, s, meet)
    right, x = [], meet
    while x != t:
        x = prB[x]
        right.append(x)
    return mu, left + right, settled


# ---- ALT --------------------------------------------------------------------
def sssp(adj, s, n):
    dist = [INF] * n
    dist[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        d, u = heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heappush(pq, (nd, v))
    return dist


class ALT:
    def __init__(self, g, k=8, seed=0):
        self.g, self.k = g, k
        rng = random.Random(seed)
        n = g.n
        d0 = np.array(sssp(g.out, rng.randrange(n), n))
        first = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
        self.landmarks = [first]
        Fs = [sssp(g.out, first, n)]       # d(landmark, v)
        Bs = [sssp(g.inn, first, n)]       # d(v, landmark)
        mind = np.array(Fs[0])
        while len(self.landmarks) < k:     # farthest-point selection
            nxt = int(np.argmax(np.where(np.isfinite(mind), mind, -1)))
            self.landmarks.append(nxt)
            Fn = sssp(g.out, nxt, n)
            Fs.append(Fn)
            Bs.append(sssp(g.inn, nxt, n))
            mind = np.minimum(mind, np.array(Fn))
        self.F, self.B = Fs, Bs

    def query(self, s, t):
        F, B, K = self.F, self.B, range(self.k)
        tf = [F[i][t] for i in K]
        tb = [B[i][t] for i in K]

        def h(v):
            best = 0.0
            for i in K:
                a = tf[i] - F[i][v]
                b = B[i][v] - tb[i]
                if a > best:
                    best = a
                if b > best:
                    best = b
            return best
        return astar_generic(self.g, s, t, h)


# ---- Contraction Hierarchies ------------------------------------------------
class CH:
    def __init__(self, g, settle_limit=300):
        self.g, self.settle_limit = g, settle_limit
        self.n_shortcuts = 0

    def preprocess(self, verbose=False):
        g, n = self.g, self.g.n
        out = [dict() for _ in range(n)]
        inn = [dict() for _ in range(n)]
        for (u, v), w in g.w.items():
            out[u][v] = w
            inn[v][u] = w
        mid = {}
        deleted = [0] * n
        lim = self.settle_limit

        def shortcuts(v):
            res = []
            ins, outs = inn[v], out[v]
            if not ins or not outs:
                return res
            maxout = max(outs.values())
            for u, wu in ins.items():
                limit = wu + maxout
                dist, done, pq, cnt = {u: 0.0}, set(), [(0.0, u)], 0
                while pq:                                  # witness search
                    d, x = heappop(pq)
                    if x in done:
                        continue
                    done.add(x)
                    cnt += 1
                    if d > limit or cnt > lim:
                        break
                    for y, wy in out[x].items():
                        if y == v:
                            continue
                        nd = d + wy
                        if nd < dist.get(y, INF):
                            dist[y] = nd
                            heappush(pq, (nd, y))
                for w2, wo in outs.items():
                    if w2 == u:
                        continue
                    c = wu + wo
                    if dist.get(w2, INF) > c:              # no witness -> shortcut
                        res.append((u, w2, c))
            return res

        def prio(v, sc):
            return len(sc) - len(inn[v]) - len(out[v]) + deleted[v]

        pq = [(prio(v, shortcuts(v)), v) for v in range(n)]
        heapq.heapify(pq)
        up_out, up_in = [None] * n, [None] * n
        rank, order = [0] * n, 0
        while pq:
            _, v = heappop(pq)
            sc = shortcuts(v)
            p = prio(v, sc)
            if pq and p > pq[0][0]:                        # lazy update
                heappush(pq, (p, v))
                continue
            up_out[v] = list(out[v].items())
            up_in[v] = list(inn[v].items())
            for u, w2, c in sc:
                if c < out[u].get(w2, INF):
                    out[u][w2] = c
                    inn[w2][u] = c
                    mid[(u, w2)] = v
                    self.n_shortcuts += 1
            for u in inn[v]:
                del out[u][v]
                deleted[u] += 1
            for w2 in out[v]:
                del inn[w2][v]
                deleted[w2] += 1
            rank[v] = order
            order += 1
            if verbose and order % 5000 == 0:
                print(f"    contracted {order}/{n}")
        self.up_out, self.up_in, self.rank, self.mid = up_out, up_in, rank, mid

    def _unpack(self, a, b):
        path, stack = [a], [(a, b)]
        while stack:
            x, y = stack.pop()
            m = self.mid.get((x, y))
            if m is None:
                path.append(y)
            else:
                stack.append((m, y))
                stack.append((x, m))
        return path

    def query(self, s, t):
        if s == t:
            return 0.0, [s], 1
        dF, dB, prF, prB = {s: 0.0}, {t: 0.0}, {}, {}
        pF, pB = [(0.0, s)], [(0.0, t)]
        doneF, doneB = set(), set()
        best, meet, settled = INF, None, 0
        while pF or pB:
            tF = pF[0][0] if pF else INF
            tB = pB[0][0] if pB else INF
            if min(tF, tB) >= best:
                break
            if tF <= tB:
                d, u = heappop(pF)
                if u in doneF:
                    continue
                doneF.add(u)
                settled += 1
                if u in dB and d + dB[u] < best:
                    best, meet = d + dB[u], u
                for v, w in self.up_out[u]:
                    nd = d + w
                    if nd < dF.get(v, INF):
                        dF[v] = nd
                        prF[v] = u
                        heappush(pF, (nd, v))
                        if v in dB and nd + dB[v] < best:
                            best, meet = nd + dB[v], v
            else:
                d, u = heappop(pB)
                if u in doneB:
                    continue
                doneB.add(u)
                settled += 1
                if u in dF and d + dF[u] < best:
                    best, meet = d + dF[u], u
                for v, w in self.up_in[u]:
                    nd = d + w
                    if nd < dB.get(v, INF):
                        dB[v] = nd
                        prB[v] = u
                        heappush(pB, (nd, v))
                        if v in dF and nd + dF[v] < best:
                            best, meet = nd + dF[v], v
        if meet is None:
            return INF, None, settled
        arcs, x = [], meet
        while x != s:
            p = prF[x]
            arcs.append((p, x))
            x = p
        arcs.reverse()
        x = meet
        while x != t:
            nx_ = prB[x]
            arcs.append((x, nx_))
            x = nx_
        path = [s]
        for a, b in arcs:
            path.extend(self._unpack(a, b)[1:])
        return best, path, settled


# =============================================================================
# 3. QUERY SETS
# =============================================================================
def make_queries(g, n_q, seed, facility_nodes=None):
    rng = random.Random(seed)
    n = g.n

    def pair():
        while True:
            a, b = rng.randrange(n), rng.randrange(n)
            if a != b:
                return a, b

    qsets = {"random": [pair() for _ in range(n_q)]}
    pool = sorted((pair() for _ in range(n_q * 6)), key=lambda p: g.euclid(*p))
    third = len(pool) // 3
    for name, chunk in zip(("short", "medium", "long"),
                           (pool[:third], pool[third:2 * third], pool[2 * third:])):
        qsets[name] = rng.sample(chunk, min(n_q, len(chunk)))
    if facility_nodes:
        per = max(1, n_q // len(facility_nodes))
        em = [(f, rng.randrange(n)) for f in facility_nodes for _ in range(per)]
        qsets["emergency"] = [(a, b) for a, b in em if a != b]
    return qsets


def _facility_gdf_from_pbf(ox, place, G):
    """Hospital and fire-station points from the cached Ghana extract."""
    import osmium
    import geopandas as gpd
    from shapely.geometry import Point, LineString, Polygon
    from shapely.prepared import prep

    pbf_path = os.path.join("cache", "ghana-latest.osm.pbf")
    if not os.path.exists(pbf_path):
        raise FileNotFoundError(
            "The Ghana extract is not cached, so hospital and fire-station "
            "locations cannot be read while Overpass is unavailable."
        )
    polygon = ox.geocode_to_gdf(place).union_all()
    prepared = prep(polygon)
    minx, miny, maxx, maxy = polygon.bounds
    wanted = {"hospital", "fire_station"}

    class _Facilities(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.points = []

        def _keep(self, geom):
            return prepared.intersects(geom)

        def node(self, n):
            if n.tags.get("amenity") not in wanted or not n.location.valid():
                return
            if minx <= n.lon <= maxx and miny <= n.lat <= maxy and self._keep(Point(n.lon, n.lat)):
                self.points.append((n.lon, n.lat))

        def way(self, w):
            if w.tags.get("amenity") not in wanted:
                return
            coords = []
            try:
                for node in w.nodes:
                    if not node.location.valid():
                        return
                    coords.append((node.lon, node.lat))
            except osmium.InvalidLocationError:
                return
            if len(coords) < 2:
                return
            lons = [lon for lon, _ in coords]
            lats = [lat for _, lat in coords]
            if max(lons) < minx or min(lons) > maxx or max(lats) < miny or min(lats) > maxy:
                return
            if len(coords) >= 4 and coords[0] == coords[-1]:
                geom = Polygon(coords)
            else:
                geom = LineString(coords)
            if not self._keep(geom):
                return
            center = geom.centroid
            self.points.append((center.x, center.y))

    print("Reading hospitals and fire stations from the Ghana extract.")
    handler = _Facilities()
    handler.apply_file(pbf_path, locations=True)
    if not handler.points:
        raise RuntimeError(f"No hospitals or fire stations found in the Ghana extract for {place!r}.")
    return gpd.GeoDataFrame(
        geometry=[Point(lon, lat) for lon, lat in handler.points], crs="EPSG:4326",
    ).to_crs(G.graph["crs"])


def get_facility_nodes(place, G, g):
    import osmnx as ox
    tags = {"amenity": ["hospital", "fire_station"]}
    try:
        gdf = _overpass_call(
            ox, "Facilities",
            lambda: ox.features_from_place(place, tags=tags).to_crs(G.graph["crs"]),
        )
    except OverpassUnavailable as exc:
        print(exc)
        gdf = _facility_gdf_from_pbf(ox, place, G)
    pts = gdf.geometry.centroid
    osm_nodes = set(ox.distance.nearest_nodes(G, pts.x.values, pts.y.values))
    return [g.idx[o] for o in osm_nodes if o in g.idx]


# =============================================================================
# 4. BENCHMARK HARNESS
# =============================================================================
def timed_build(builder, measure_memory):
    t0 = time.perf_counter()
    obj = builder()
    secs = time.perf_counter() - t0
    peak = np.nan
    if measure_memory:
        tracemalloc.start()
        builder()
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
    return obj, secs, peak


def run_weight(g, qsets, args, rows, prep_rows):
    algos = {"dijkstra": lambda s, t: dijkstra(g, s, t),
             "astar": lambda s, t: astar(g, s, t),
             "bidirectional": lambda s, t: bidirectional(g, s, t)}
    wl = g.name

    alt, secs, peak = timed_build(lambda: ALT(g, args.landmarks, args.seed), args.memory)
    algos["alt"] = alt.query
    prep_rows.append(dict(weight=wl, algo="alt", prep_s=secs, peak_mb=peak,
                          extra=f"{args.landmarks} landmarks"))
    print(f"  ALT preprocessing: {secs:.1f}s")

    if not args.skip_ch:
        ch, secs, peak = timed_build(lambda: _ch_build(g, args), args.memory)
        algos["ch"] = ch.query
        prep_rows.append(dict(weight=wl, algo="ch", prep_s=secs, peak_mb=peak,
                              extra=f"{ch.n_shortcuts} shortcuts (+{100*ch.n_shortcuts/max(g.m,1):.0f}% edges)"))
        print(f"  CH preprocessing: {secs:.1f}s, {ch.n_shortcuts} shortcuts")

    nx_algos = {}
    if not args.skip_nx:
        H = g.to_networkx()
        hs, xs, ys = g.hscale, g.xs, g.ys
        hfun = lambda a, b: hs * math.hypot(xs[a] - xs[b], ys[a] - ys[b])
        nx_algos = {
            "nx_dijkstra": lambda s, t: (*nx.single_source_dijkstra(H, s, target=t)[:2], np.nan),
            "nx_astar": lambda s, t: (lambda p: (g.path_cost(p), p, np.nan))(
                nx.astar_path(H, s, t, heuristic=hfun, weight="weight")),
            "nx_bidir": lambda s, t: (*nx.bidirectional_dijkstra(H, s, t)[:2], np.nan),
        }
        algos.update(nx_algos)

    rng = random.Random(args.seed + 1)
    for qs_name, qs in qsets.items():
        print(f"  query set '{qs_name}' ({len(qs)} queries)")
        for qid, (s, t) in enumerate(qs):
            order = list(algos)
            rng.shuffle(order)                      # remove order/caching bias
            results = {}
            for name in order:
                if name in nx_algos and qid >= args.nx_queries:
                    continue
                fn = algos[name]
                best_t = INF
                gc.collect()
                gc.disable()
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    res = fn(s, t)
                    best_t = min(best_t, time.perf_counter() - t0)
                gc.enable()
                results[name] = (res, best_t)
            ref = results["dijkstra"][0][0]
            for name, ((d, path, settled), tm) in results.items():
                cost = g.path_cost(path) if path else INF
                ok_d = abs(d - ref) <= 1e-6 * max(1.0, ref)
                ok_p = abs(cost - ref) <= 1e-6 * max(1.0, ref)
                rows.append(dict(weight=wl, qset=qs_name, qid=qid, src=s, dst=t,
                                 algo=name, dist=d, time_ms=tm * 1e3, settled=settled,
                                 euclid_m=g.euclid(s, t), correct=bool(ok_d and ok_p)))


def _ch_build(g, args):
    ch = CH(g, settle_limit=args.ch_settle_limit)
    ch.preprocess(verbose=args.verbose)
    return ch


# =============================================================================
# 5. ANALYSIS
# =============================================================================
def analyse(df, prep, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    grp = df.groupby(["weight", "qset", "algo"])
    summ = grp.agg(n=("time_ms", "size"), mean_ms=("time_ms", "mean"),
                   median_ms=("time_ms", "median"),
                   p95_ms=("time_ms", lambda x: x.quantile(.95)),
                   mean_settled=("settled", "mean"),
                   correct_pct=("correct", lambda x: 100 * x.mean())).reset_index()
    # Pair each algorithm with Dijkstra on the queries that algorithm actually ran.
    # NetworkX is limited to the first nx_queries of each set, so its speed-up
    # must not use Dijkstra's mean over the full query set.
    keys = ["weight", "qset", "qid"]
    dijkstra_ms = df.loc[df.algo == "dijkstra", keys + ["time_ms"]].rename(columns={"time_ms": "dijkstra_ms"})
    paired = df.merge(dijkstra_ms, on=keys, how="inner")
    paired_means = paired.groupby(["weight", "qset", "algo"])[["dijkstra_ms", "time_ms"]].mean()
    paired_means["speedup_vs_dijkstra"] = paired_means.dijkstra_ms / paired_means.time_ms
    summ = summ.merge(paired_means["speedup_vs_dijkstra"].reset_index(),
                      on=["weight", "qset", "algo"], how="left")

    tests = []
    for (w, q), sub in df.groupby(["weight", "qset"]):
        piv = sub.pivot(index="qid", columns="algo", values="time_ms")
        for a in piv.columns:
            if a == "dijkstra":
                continue
            pair = piv[["dijkstra", a]].dropna()
            if len(pair) > 5 and not np.allclose(pair["dijkstra"], pair[a]):
                stat, p = stats.wilcoxon(pair["dijkstra"], pair[a])
                tests.append(dict(weight=w, qset=q, algo=a, n=len(pair), wilcoxon_p=p))
    summ.round(4).to_csv(os.path.join(out_dir, "summary_by_algorithm.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(out_dir, "wilcoxon_vs_dijkstra.csv"), index=False)
    pd.DataFrame(prep).to_csv(os.path.join(out_dir, "preprocessing.csv"), index=False)

    # amortisation: queries needed before preprocessing pays off vs Dijkstra
    am = []
    for r in pd.DataFrame(prep).itertuples():
        for q in ["random"]:
            sub = summ[(summ.weight == r.weight) & (summ.qset == q)].set_index("algo")
            if r.algo in sub.index:
                gain_ms = sub.loc["dijkstra", "mean_ms"] - sub.loc[r.algo, "mean_ms"]
                am.append(dict(weight=r.weight, algo=r.algo, prep_s=r.prep_s,
                               break_even_queries=(r.prep_s * 1e3 / gain_ms) if gain_ms > 0 else np.nan))
    pd.DataFrame(am).to_csv(os.path.join(out_dir, "break_even.csv"), index=False)

    for w, sub in df.groupby("weight"):
        order = [a for a in ["dijkstra", "astar", "bidirectional", "alt", "ch",
                             "nx_dijkstra", "nx_astar", "nx_bidir"] if a in sub.algo.unique()]
        s_ = sub[sub.qset == "random"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].boxplot([s_[s_.algo == a].time_ms for a in order], tick_labels=order, showfliers=False)
        ax[0].set_yscale("log"); ax[0].set_ylabel("query time (ms, log)"); ax[0].set_title(f"Query time ({w}, random OD pairs)")
        ax[0].tick_params(axis="x", rotation=45)
        ax[1].bar(order, [s_[s_.algo == a].settled.mean() for a in order])
        ax[1].set_yscale("log"); ax[1].set_ylabel("mean settled nodes (log)"); ax[1].set_title("Search space")
        ax[1].tick_params(axis="x", rotation=45)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"fig_time_settled_{w}.png"), dpi=200); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for a in [x for x in ["dijkstra", "astar", "bidirectional", "alt", "ch"] if x in order]:
            d = s_[s_.algo == a]
            ax.scatter(d.euclid_m / 1e3, d.time_ms, s=8, alpha=.5, label=a)
        ax.set_yscale("log"); ax.set_xlabel("straight-line distance (km)"); ax.set_ylabel("query time (ms, log)")
        ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"fig_time_vs_distance_{w}.png"), dpi=200); plt.close(fig)

    print("\n=== SUMMARY (random query set) ===")
    print(summ[summ.qset == "random"].round(3).to_string(index=False))
    print("\n=== PREPROCESSING ===")
    print(pd.DataFrame(prep).round(2).to_string(index=False))
    bad = df[~df.correct]
    print(f"\nCorrectness: {len(df) - len(bad)}/{len(df)} results match the Dijkstra reference")
    if len(bad):
        bad.to_csv(os.path.join(out_dir, "INCORRECT_RESULTS.csv"), index=False)


# =============================================================================
# 6. MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", default="Accra, Ghana")
    ap.add_argument("--cache", default="accra_drive.graphml")
    ap.add_argument("--synthetic", type=int, default=0, help="side length of synthetic grid (offline test)")
    ap.add_argument("--weights", nargs="+", default=["length", "travel_time"])
    ap.add_argument("--n-queries", type=int, default=300)
    ap.add_argument("--nx-queries", type=int, default=50, help="NetworkX baselines run on first N queries per set")
    ap.add_argument("--landmarks", type=int, default=8)
    ap.add_argument("--ch-settle-limit", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--memory", action="store_true", help="also measure peak memory of preprocessing")
    ap.add_argument("--skip-ch", action="store_true")
    ap.add_argument("--skip-nx", action="store_true")
    ap.add_argument("--no-emergency", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)

    graphs, facilities = {}, None
    if args.synthetic:
        graphs = build_synthetic(args.synthetic, args.seed)
        graphs = {w: graphs[w] for w in args.weights if w in graphs}
    else:
        G = build_accra_graph(args.place, args.cache)
        print("Network:", network_descriptives(G, args.out))
        graphs = {w: RoadGraph.from_osmnx(G, w) for w in args.weights}
        if not args.no_emergency:
            try:
                facilities = get_facility_nodes(args.place, G, next(iter(graphs.values())))
                print(f"Found {len(facilities)} hospital/fire-station nodes")
            except Exception as e:
                print("Facility download failed, skipping emergency query set:", e)

    for w, g in graphs.items():
        g.name = w
        print(f"[{w}] nodes={g.n:,} edges={g.m:,} heuristic scale={g.hscale:.5f}")

    rows, prep = [], []
    first = next(iter(graphs.values()))
    qsets = make_queries(first, args.n_queries, args.seed, facilities)   # same OD pairs for all weights
    pd.DataFrame([(k, a, b) for k, v in qsets.items() for a, b in v],
                 columns=["qset", "src", "dst"]).to_csv(os.path.join(args.out, "queries.csv"), index=False)

    for w, g in graphs.items():
        print(f"\n=== Weight: {w} ===")
        run_weight(g, qsets, args, rows, prep)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "raw_results.csv"), index=False)
    analyse(df, prep, args.out)
    print(f"\nAll outputs written to ./{args.out}/")


if __name__ == "__main__":
    main()
