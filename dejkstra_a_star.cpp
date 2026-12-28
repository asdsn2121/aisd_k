#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

constexpr int INF = std::numeric_limits<int>::max() / 4;

struct Point {
  int x;
  int y;
};

struct Edge {
  int to;
  int weight;
};

struct Node {
  int dist;
  int u;
  bool operator>(const Node &other) const { return dist > other.dist; }
};

struct ANode {
  int f;
  int h;
  int u;
  bool operator>(const ANode &other) const {
    if (f != other.f)
      return f > other.f;
    return h > other.h;
  }
};

using Graph = std::vector<std::vector<Edge>>;

struct SearchResult {
  int dist = INF;
  int expanded = 0;
  std::size_t peak_mem_bytes = 0;
  std::vector<int> path;
  std::vector<uint8_t> visited;
};

inline int manhattan(const Point &a, const Point &b) {
  return std::abs(a.x - b.x) + std::abs(a.y - b.y);
}

std::vector<Point> generate_places(int grid_n, int num_places,
                                   std::mt19937 &rng) {
  assert(num_places < grid_n * grid_n);
  std::vector<uint8_t> used(grid_n * grid_n, 0);
  std::uniform_int_distribution<int> coord(0, grid_n - 1);

  std::vector<Point> places;
  places.reserve(num_places);
  while (static_cast<int>(places.size()) < num_places) {
    int x = coord(rng);
    int y = coord(rng);
    int id = y * grid_n + x;
    if (!used[id]) {
      used[id] = 1;
      places.push_back({x, y});
    }
  }
  return places;
}

void add_undirected_edge(Graph &adj, int u, int v, int w) {
  for (const auto &e : adj[u]) {
    if (e.to == v)
      return;
  }
  adj[u].push_back({v, w});
  adj[v].push_back({u, w});
}

Graph build_neighbor_graph(const std::vector<Point> &places, int k_neighbors,
                           int start, int goal) {
  int n = static_cast<int>(places.size());
  Graph adj(n);

  std::vector<std::pair<int, int>> candidates;
  candidates.reserve(n);

  for (int u = 0; u < n; ++u) {
    candidates.clear();
    for (int v = 0; v < n; ++v) {
      if (u == v)
        continue;
      if ((u == start && v == goal) || (u == goal && v == start))
        continue;
      candidates.push_back({manhattan(places[u], places[v]), v});
    }
    int take = std::min(k_neighbors, static_cast<int>(candidates.size()));
    std::partial_sort(candidates.begin(), candidates.begin() + take,
                      candidates.end());
    for (int i = 0; i < take; ++i) {
      add_undirected_edge(adj, u, candidates[i].second, candidates[i].first);
    }
  }
  return adj;
}

bool verify_consistency(const Graph &adj, const std::vector<Point> &places,
                        int goal) {
  int n = static_cast<int>(adj.size());
  for (int u = 0; u < n; ++u) {
    int hu = manhattan(places[u], places[goal]);
    for (const auto &e : adj[u]) {
      int hv = manhattan(places[e.to], places[goal]);
      if (hu > e.weight + hv)
        return false;
    }
  }
  return true;
}

SearchResult dijkstra(const Graph &adj, int start, int goal) {
  int k = static_cast<int>(adj.size());
  std::vector<int> dist(k, INF);
  std::vector<int> parent(k, -1);
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;

  SearchResult res;
  res.visited.assign(k, 0);

  dist[start] = 0;
  pq.push({0, start});
  std::size_t max_pq_size = pq.size();

  while (!pq.empty()) {
    auto [d, u] = pq.top();
    pq.pop();

    if (d > dist[u])
      continue;
    res.visited[u] = 1;
    ++res.expanded;

    if (u == goal) {
      res.dist = d;
      break;
    }

    for (const auto &edge : adj[u]) {
      int nd = d + edge.weight;
      if (nd < dist[edge.to]) {
        dist[edge.to] = nd;
        parent[edge.to] = u;
        pq.push({nd, edge.to});
        if (pq.size() > max_pq_size) {
          max_pq_size = pq.size();
        }
      }
    }
  }

  res.peak_mem_bytes = dist.capacity() * sizeof(int) +
                       parent.capacity() * sizeof(int) +
                       max_pq_size * sizeof(Node);

  if (res.dist != INF) {
    for (int cur = goal; cur != -1; cur = parent[cur]) {
      res.path.push_back(cur);
    }
    std::reverse(res.path.begin(), res.path.end());
  }
  return res;
}

SearchResult astar(const Graph &adj, const std::vector<Point> &places,
                   int start, int goal) {
  int k = static_cast<int>(adj.size());
  std::vector<int> g(k, INF);
  std::vector<int> parent(k, -1);
  std::priority_queue<ANode, std::vector<ANode>, std::greater<ANode>> pq;

  SearchResult res;
  res.visited.assign(k, 0);

  int h_start = manhattan(places[start], places[goal]);
  g[start] = 0;
  pq.push({h_start, h_start, start});
  std::size_t max_pq_size = pq.size();

  while (!pq.empty()) {
    auto [f, hv, u] = pq.top();
    pq.pop();

    if (f - hv > g[u])
      continue;
    res.visited[u] = 1;
    ++res.expanded;

    if (u == goal) {
      res.dist = g[u];
      break;
    }

    for (const auto &edge : adj[u]) {
      int ng = g[u] + edge.weight;
      if (ng < g[edge.to]) {
        g[edge.to] = ng;
        parent[edge.to] = u;
        int nh = manhattan(places[edge.to], places[goal]);
        pq.push({ng + nh, nh, edge.to});
        if (pq.size() > max_pq_size) {
          max_pq_size = pq.size();
        }
      }
    }
  }

  res.peak_mem_bytes = g.capacity() * sizeof(int) +
                       parent.capacity() * sizeof(int) +
                       max_pq_size * sizeof(ANode);

  if (res.dist != INF) {
    for (int cur = goal; cur != -1; cur = parent[cur]) {
      res.path.push_back(cur);
    }
    std::reverse(res.path.begin(), res.path.end());
  }
  return res;
}

void print_grid_15x15(const std::string &title, int grid_n,
                      const std::vector<Point> &places, int start, int goal,
                      const SearchResult &res) {
  std::vector<std::string> board(grid_n, std::string(grid_n, '.'));

  for (const auto &p : places) {
    board[p.y][p.x] = '#';
  }
  for (int i = 0; i < static_cast<int>(places.size()); ++i) {
    if (res.visited[i]) {
      board[places[i].y][places[i].x] = '+';
    }
  }
  for (int idx : res.path) {
    board[places[idx].y][places[idx].x] = '*';
  }
  board[places[start].y][places[start].x] = 'S';
  board[places[goal].y][places[goal].x] = 'G';

  std::cout << "[" << title << "] dist=" << res.dist
            << ", expanded=" << res.expanded << "\n";
  for (int y = 0; y < grid_n; ++y) {
    std::cout << board[y] << "\n";
  }
  std::cout << "\n";
}

int main() {
  std::mt19937 rng(42);
  struct Config {
    int grid_n;
    int num_places;
  };
  const std::vector<Config> configs = {
      {50, 50}, {100, 150}, {200, 400}, {300, 900}, {500, 2000}};
  const int k_neighbors = 4;
  const int trials = 200;

  std::cout << std::left << std::setw(12) << "Grid (N^2)" << std::setw(10)
            << "K places" << std::setw(10) << "Fill %" << std::setw(14)
            << "Dijk (us)" << std::setw(12) << "A* (us)" << std::setw(12)
            << "Dijk nodes" << std::setw(11) << "A* nodes" << std::setw(11)
            << "Dijk KB" << std::setw(11) << "A* KB" << std::setw(9)
            << "Speedup"
            << "\n";
  std::cout << std::string(113, '-') << "\n";

  bool all_consistent = true;

  for (const auto &cfg : configs) {
    int cells = cfg.grid_n * cfg.grid_n;
    double fill_pct = 100.0 * static_cast<double>(cfg.num_places) / cells;
    double total_d_us = 0.0, total_a_us = 0.0;
    long long total_d_exp = 0, total_a_exp = 0;
    double total_d_kb = 0.0, total_a_kb = 0.0;
    int valid = 0;

    while (valid < trials) {
      auto places = generate_places(cfg.grid_n, cfg.num_places, rng);

      int start = 0;
      int goal = 1;
      int max_dist = -1;
      for (int i = 0; i < cfg.num_places; ++i) {
        int d = manhattan(places[0], places[i]);
        if (d > max_dist) {
          max_dist = d;
          goal = i;
        }
      }

      Graph adj = build_neighbor_graph(places, k_neighbors, start, goal);
      if (!verify_consistency(adj, places, goal)) {
        all_consistent = false;
      }

      auto t1 = std::chrono::high_resolution_clock::now();
      SearchResult res_d = dijkstra(adj, start, goal);
      auto t2 = std::chrono::high_resolution_clock::now();

      if (res_d.dist == INF)
        continue;

      auto t3 = std::chrono::high_resolution_clock::now();
      SearchResult res_a = astar(adj, places, start, goal);
      auto t4 = std::chrono::high_resolution_clock::now();

      assert(res_d.dist == res_a.dist);

      total_d_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
      total_a_us += std::chrono::duration<double, std::micro>(t4 - t3).count();
      total_d_exp += res_d.expanded;
      total_a_exp += res_a.expanded;
      total_d_kb += static_cast<double>(res_d.peak_mem_bytes) / 1024.0;
      total_a_kb += static_cast<double>(res_a.peak_mem_bytes) / 1024.0;
      ++valid;
    }

    double avg_d_us = total_d_us / trials;
    double avg_a_us = total_a_us / trials;
    double avg_d_exp = static_cast<double>(total_d_exp) / trials;
    double avg_a_exp = static_cast<double>(total_a_exp) / trials;
    double avg_d_kb = total_d_kb / trials;
    double avg_a_kb = total_a_kb / trials;

    std::string label =
        std::to_string(cfg.grid_n) + "x" + std::to_string(cfg.grid_n);
    std::cout << std::left << std::setw(12) << label << std::setw(10)
              << cfg.num_places << std::fixed << std::setprecision(2)
              << std::setw(10) << fill_pct << std::setw(14) << avg_d_us
              << std::setw(12) << avg_a_us << std::setprecision(1)
              << std::setw(12) << avg_d_exp << std::setw(11) << avg_a_exp
              << std::setw(11) << avg_d_kb << std::setw(11) << avg_a_kb
              << std::setprecision(2) << (avg_d_us / avg_a_us) << "x\n";
  }

  std::cout << "\nHeuristic consistency (triangle inequality): "
            << (all_consistent ? "PASSED" : "FAILED") << "\n\n";

  {
    const int vis_n = 15;
    const int vis_places = 25;
    std::mt19937 vis_rng(42);
    auto places = generate_places(vis_n, vis_places, vis_rng);

    int start = 0;
    int goal = 1;
    int max_dist = -1;
    for (int i = 0; i < vis_places; ++i) {
      int d = manhattan(places[0], places[i]);
      if (d > max_dist) {
        max_dist = d;
        goal = i;
      }
    }

    Graph adj = build_neighbor_graph(places, k_neighbors, start, goal);
    SearchResult res_d = dijkstra(adj, start, goal);
    SearchResult res_a = astar(adj, places, start, goal);

    std::cout
        << "Legend: . empty, # object, + visited, * path, S start, G goal\n\n";
    print_grid_15x15("Dijkstra 15x15", vis_n, places, start, goal, res_d);
    print_grid_15x15("A* 15x15", vis_n, places, start, goal, res_a);
  }

  return 0;
}
