#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct Node {
    int x, y;
    float g;
    float h;
    float f;

    bool operator>(const Node& other) const {
        return f > other.f;
    }
};

inline float heuristic(int x1, int y1, int x2, int y2) {
    return static_cast<float>(std::abs(x1 - x2) + std::abs(y1 - y2));
}

struct SearchResult {
    bool found = false;
    int nodes_visited = 0;
    int64_t operations = 0;
    size_t memory_bytes = 0;
    float path_cost = -1.0f;
    double time_ms = 0.0;
    std::vector<std::pair<int, int>> path;
    std::vector<std::pair<int, int>> visited_nodes;
};

std::vector<std::pair<int, int>> reconstructPath(int width,
                                                 int start_x, int start_y,
                                                 int goal_x, int goal_y,
                                                 const std::vector<int>& parent) {
    std::vector<std::pair<int, int>> path;
    int start_idx = start_y * width + start_x;
    int curr_idx = goal_y * width + goal_x;

    while (curr_idx != -1) {
        path.push_back({curr_idx % width, curr_idx / width});
        if (curr_idx == start_idx) break;
        curr_idx = parent[curr_idx];
    }
    std::reverse(path.begin(), path.end());
    return path;
}

SearchResult runDijkstra(int width, int height,
                         int start_x, int start_y,
                         int goal_x, int goal_y,
                         const std::vector<std::vector<int>>& obstacles,
                         bool record_details = false) {
    using Clock = std::chrono::high_resolution_clock;
    auto t_start = Clock::now();

    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    std::vector<std::vector<float>> dist(height, std::vector<float>(width, 1e9f));
    std::vector<std::vector<uint8_t>> visited(height, std::vector<uint8_t>(width, 0));
    std::vector<int> parent;
    if (record_details) {
        parent.assign(static_cast<size_t>(width) * static_cast<size_t>(height), -1);
    }

    int visited_count = 0;
    int64_t ops = 0;
    size_t max_pq_size = 0;
    std::vector<std::pair<int, int>> visited_nodes;

    dist[start_y][start_x] = 0.0f;
    pq.push({start_x, start_y, 0.0f, 0.0f, 0.0f});
    ops++;

    const int dx[4] = {0, 0, 1, -1};
    const int dy[4] = {1, -1, 0, 0};

    bool found = false;
    float final_cost = -1.0f;

    while (!pq.empty()) {
        if (pq.size() > max_pq_size) max_pq_size = pq.size();
        Node curr = pq.top();
        pq.pop();
        ops++;

        if (visited[curr.y][curr.x]) continue;
        visited[curr.y][curr.x] = 1;
        visited_count++;
        if (record_details) {
            visited_nodes.push_back({curr.x, curr.y});
        }

        if (curr.x == goal_x && curr.y == goal_y) {
            found = true;
            final_cost = curr.g;
            break;
        }

        for (int i = 0; i < 4; ++i) {
            int nx = curr.x + dx[i];
            int ny = curr.y + dy[i];

            if (nx >= 0 && nx < width && ny >= 0 && ny < height && obstacles[ny][nx] == 0) {
                ops++;
                float new_g = curr.g + 1.0f;
                if (new_g < dist[ny][nx]) {
                    dist[ny][nx] = new_g;
                    if (record_details) {
                        parent[ny * width + nx] = curr.y * width + curr.x;
                    }
                    pq.push({nx, ny, new_g, 0.0f, new_g});
                    ops++;
                }
            }
        }
    }

    auto t_end = Clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    std::vector<std::pair<int, int>> path;
    if (found && record_details) {
        path = reconstructPath(width, start_x, start_y, goal_x, goal_y, parent);
    }

    size_t grid_cells = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t mem_bytes = grid_cells * (sizeof(float) + sizeof(uint8_t)) + max_pq_size * sizeof(Node);
    if (record_details) {
        mem_bytes += grid_cells * sizeof(int);
    }

    return {found, visited_count, ops, mem_bytes, final_cost, elapsed_ms, std::move(path), std::move(visited_nodes)};
}

SearchResult runAStar(int width, int height,
                      int start_x, int start_y,
                      int goal_x, int goal_y,
                      const std::vector<std::vector<int>>& obstacles,
                      bool record_details = false) {
    using Clock = std::chrono::high_resolution_clock;
    auto t_start = Clock::now();

    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    std::vector<std::vector<float>> g_score(height, std::vector<float>(width, 1e9f));
    std::vector<std::vector<uint8_t>> visited(height, std::vector<uint8_t>(width, 0));
    std::vector<int> parent;
    if (record_details) {
        parent.assign(static_cast<size_t>(width) * static_cast<size_t>(height), -1);
    }

    int visited_count = 0;
    int64_t ops = 0;
    size_t max_pq_size = 0;
    std::vector<std::pair<int, int>> visited_nodes;

    g_score[start_y][start_x] = 0.0f;
    float h_start = heuristic(start_x, start_y, goal_x, goal_y);
    pq.push({start_x, start_y, 0.0f, h_start, h_start});
    ops++;

    const int dx[4] = {0, 0, 1, -1};
    const int dy[4] = {1, -1, 0, 0};

    bool found = false;
    float final_cost = -1.0f;

    while (!pq.empty()) {
        if (pq.size() > max_pq_size) max_pq_size = pq.size();
        Node curr = pq.top();
        pq.pop();
        ops++;

        if (visited[curr.y][curr.x]) continue;
        visited[curr.y][curr.x] = 1;
        visited_count++;
        if (record_details) {
            visited_nodes.push_back({curr.x, curr.y});
        }

        if (curr.x == goal_x && curr.y == goal_y) {
            found = true;
            final_cost = curr.g;
            break;
        }

        for (int i = 0; i < 4; ++i) {
            int nx = curr.x + dx[i];
            int ny = curr.y + dy[i];

            if (nx >= 0 && nx < width && ny >= 0 && ny < height && obstacles[ny][nx] == 0) {
                ops++;
                float new_g = curr.g + 1.0f;
                if (new_g < g_score[ny][nx]) {
                    g_score[ny][nx] = new_g;
                    if (record_details) {
                        parent[ny * width + nx] = curr.y * width + curr.x;
                    }
                    float h = heuristic(nx, ny, goal_x, goal_y);
                    float f = new_g + h;
                    pq.push({nx, ny, new_g, h, f});
                    ops++;
                }
            }
        }
    }

    auto t_end = Clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    std::vector<std::pair<int, int>> path;
    if (found && record_details) {
        path = reconstructPath(width, start_x, start_y, goal_x, goal_y, parent);
    }

    size_t grid_cells = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t mem_bytes = grid_cells * (sizeof(float) + sizeof(uint8_t)) + max_pq_size * sizeof(Node);
    if (record_details) {
        mem_bytes += grid_cells * sizeof(int);
    }

    return {found, visited_count, ops, mem_bytes, final_cost, elapsed_ms, std::move(path), std::move(visited_nodes)};
}

void printGrid(int width, int height,
               int start_x, int start_y,
               int goal_x, int goal_y,
               const std::vector<std::vector<int>>& obstacles,
               const SearchResult& res) {
    std::vector<std::string> grid(height, std::string(width, '.'));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (obstacles[y][x] == 1) grid[y][x] = '#';
        }
    }
    for (const auto& [x, y] : res.visited_nodes) {
        if (grid[y][x] == '.') grid[y][x] = '+';
    }
    for (const auto& [x, y] : res.path) {
        grid[y][x] = '*';
    }
    grid[start_y][start_x] = 'S';
    grid[goal_y][goal_x] = 'G';

    for (const auto& row : grid) {
        std::cout << "  " << row << "\n";
    }
    std::cout << "\n";
}

void runWallDemo() {
    int width = 30;
    int height = 15;
    std::vector<std::vector<int>> obstacles(height, std::vector<int>(width, 0));

    for (int y = 0; y < 12; ++y) {
        obstacles[y][15] = 1;
    }

    int start_x = 2, start_y = 7;
    int goal_x = 27, goal_y = 7;

    std::cout << "=== Demo 30x15 (wall, unit weights) ===\n\n";

    auto d_res = runDijkstra(width, height, start_x, start_y, goal_x, goal_y, obstacles, true);
    std::cout << "[Dijkstra]: found=" << (d_res.found ? "yes" : "no")
              << " visited=" << d_res.nodes_visited
              << " ops=" << d_res.operations
              << " mem_KB=" << std::fixed << std::setprecision(2) << d_res.memory_bytes / 1024.0
              << " time_ms=" << std::setprecision(4) << d_res.time_ms
              << " cost=" << d_res.path_cost << "\n";
    printGrid(width, height, start_x, start_y, goal_x, goal_y, obstacles, d_res);

    auto a_res = runAStar(width, height, start_x, start_y, goal_x, goal_y, obstacles, true);
    std::cout << "[A*]: found=" << (a_res.found ? "yes" : "no")
              << " visited=" << a_res.nodes_visited
              << " ops=" << a_res.operations
              << " mem_KB=" << std::fixed << std::setprecision(2) << a_res.memory_bytes / 1024.0
              << " time_ms=" << std::setprecision(4) << a_res.time_ms
              << " cost=" << a_res.path_cost << "\n";
    printGrid(width, height, start_x, start_y, goal_x, goal_y, obstacles, a_res);

    std::cout << "Check: "
              << ((d_res.found == a_res.found && std::fabs(d_res.path_cost - a_res.path_cost) < 1e-4f)
                      ? "OK"
                      : "MISMATCH")
              << "\n\n";
}

void runBenchmarkSuite() {
    const std::vector<int> sizes = {50, 100, 150, 200, 300, 400, 500};
    const int num_trials = 100;
    const double obstacle_prob = 0.25;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

    std::cout << "=== Benchmark (unit weights, 25% obstacles, " << num_trials << " graphs/size) ===\n\n";
    std::cout << std::left
              << std::setw(10) << "Grid"
              << std::setw(10) << "V"
              << std::setw(12) << "D_time(ms)"
              << std::setw(12) << "A_time(ms)"
              << std::setw(10) << "D_vis"
              << std::setw(10) << "A_vis"
              << std::setw(12) << "D_ops"
              << std::setw(12) << "A_ops"
              << std::setw(11) << "D_mem(KB)"
              << std::setw(11) << "A_mem(KB)"
              << "Speedup\n";
    std::cout << std::string(118, '-') << "\n";

    int mismatches = 0;

    for (int n : sizes) {
        double d_time_sum = 0.0, a_time_sum = 0.0;
        double d_vis_sum = 0.0, a_vis_sum = 0.0;
        double d_ops_sum = 0.0, a_ops_sum = 0.0;
        double d_mem_sum = 0.0, a_mem_sum = 0.0;

        std::uniform_int_distribution<int> coord_dist(0, n - 1);

        for (int t = 0; t < num_trials; ++t) {
            std::vector<std::vector<int>> obstacles(n, std::vector<int>(n, 0));

            for (int y = 0; y < n; ++y) {
                for (int x = 0; x < n; ++x) {
                    if (prob_dist(rng) < obstacle_prob) {
                        obstacles[y][x] = 1;
                    }
                }
            }

            int sx = coord_dist(rng), sy = coord_dist(rng);
            int gx = coord_dist(rng), gy = coord_dist(rng);
            obstacles[sy][sx] = 0;
            obstacles[gy][gx] = 0;

            auto d_res = runDijkstra(n, n, sx, sy, gx, gy, obstacles, false);
            auto a_res = runAStar(n, n, sx, sy, gx, gy, obstacles, false);

            if (d_res.found != a_res.found ||
                (d_res.found && std::fabs(d_res.path_cost - a_res.path_cost) > 1e-4f)) {
                mismatches++;
            }

            d_time_sum += d_res.time_ms;
            a_time_sum += a_res.time_ms;
            d_vis_sum += d_res.nodes_visited;
            a_vis_sum += a_res.nodes_visited;
            d_ops_sum += static_cast<double>(d_res.operations);
            a_ops_sum += static_cast<double>(a_res.operations);
            d_mem_sum += static_cast<double>(d_res.memory_bytes) / 1024.0;
            a_mem_sum += static_cast<double>(a_res.memory_bytes) / 1024.0;
        }

        double d_time_avg = d_time_sum / num_trials;
        double a_time_avg = a_time_sum / num_trials;
        double speedup = (a_time_avg > 0.0) ? (d_time_avg / a_time_avg) : 0.0;

        std::cout << std::left
                  << std::setw(10) << (std::to_string(n) + "x" + std::to_string(n))
                  << std::setw(10) << (n * n)
                  << std::fixed << std::setprecision(2)
                  << std::setw(12) << d_time_avg
                  << std::setw(12) << a_time_avg
                  << std::setprecision(0)
                  << std::setw(10) << (d_vis_sum / num_trials)
                  << std::setw(10) << (a_vis_sum / num_trials)
                  << std::setw(12) << (d_ops_sum / num_trials)
                  << std::setw(12) << (a_ops_sum / num_trials)
                  << std::setprecision(1)
                  << std::setw(11) << (d_mem_sum / num_trials)
                  << std::setw(11) << (a_mem_sum / num_trials)
                  << std::setprecision(2) << speedup << "x\n";
    }

    std::cout << "\nMismatches: " << mismatches << "\n";
}

int main() {
    runWallDemo();
    runBenchmarkSuite();
    return 0;
}
