// doli-server: HTTP API, engine supervision and data layer (spec 4, 7).
//
//   doli-server [--config FILE] [--port N] [--db CONNINFO] [--engine-bin PATH]
//               [--socket-dir DIR] [--log-dir DIR] [--runs-dir DIR] [--web-root DIR]
//               [--no-engines | --no-llm | --no-aux] [--log-level LEVEL]
//               [--print-config] [--migrate-only] [--model PROFILE]
//
// Start-up order: configuration, database migrations, engine supervisor,
// HTTP listener on 127.0.0.1. SIGTERM / SIGINT stop the listener, then the
// engines (shutdown op, SIGTERM, SIGKILL).
//
// Exit status: 0 clean, 1 configuration error, 2 bad command line,
// 3 database unavailable or migration failure.

#include <drogon/drogon.h>
#include <csignal>
#include <cerrno>
#include <filesystem>
#include <malloc.h>
#include <sys/mman.h>
#include <trantor/utils/ConcurrentTaskQueue.h>
#include <trantor/utils/Logger.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "api/chats.h"
#include "api/documents.h"
#include "api/health.h"
#include "api/http.h"
#include "api/projects.h"
#include "api/openai.h"
#include "api/runs.h"
#include "api/system.h"
#include "rag/ingest.h"
#include "store/retention.h"
#include "eval/runner.h"
#include "api/evals.h"
#include "api/web.h"
#include "rag/retrieval.h"
#include "common/build_info.h"
#include "config/config.h"
#include "common/log.h"
#include "db/migrate.h"
#include "agent/tables.h"
#include "agent/web.h"
#include "db/pg.h"
#include "gen/queue.h"
#include "gen/serving.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"
#include "telemetry/devices.h"
#include "telemetry/live.h"

namespace {

namespace srv = doli::server;
namespace log = doli::log;

[[noreturn]] void usage(const std::string& why = {}) {
  if (!why.empty()) std::cerr << "doli-server: " << why << "\n";
  std::cerr << "usage: doli-server [--config FILE] [--port N] [--db CONNINFO] [--engine-bin PATH]\n"
               "                   [--socket-dir DIR] [--log-dir DIR] [--runs-dir DIR] [--web-root DIR]\n"
               "                   [--no-engines | --no-llm | --no-aux] [--log-level LEVEL]\n"
               "                   [--print-config] [--migrate-only] [--model PROFILE]\n";
  std::exit(2);
}

struct Args {
  std::optional<std::string> config_file;
  std::optional<int> port;
  std::optional<std::string> db, engine_bin, socket_dir, log_dir, runs_dir, web_root, log_level, model;
  bool no_llm = false, no_aux = false, print_config = false, migrate_only = false;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) usage(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--config") a.config_file = value();
    else if (arg == "--port") {
      const std::string v = value();
      try {
        a.port = std::stoi(v);
      } catch (...) {
        usage("--port: not a number: " + v);
      }
    } else if (arg == "--db") a.db = value();
    else if (arg == "--engine-bin") a.engine_bin = value();
    else if (arg == "--socket-dir") a.socket_dir = value();
    else if (arg == "--log-dir") a.log_dir = value();
    else if (arg == "--runs-dir") a.runs_dir = value();
    else if (arg == "--web-root") a.web_root = value();
    else if (arg == "--log-level") a.log_level = value();
    else if (arg == "--model") a.model = value();
    else if (arg == "--no-engines") a.no_llm = a.no_aux = true;
    else if (arg == "--no-llm") a.no_llm = true;
    else if (arg == "--no-aux") a.no_aux = true;
    else if (arg == "--print-config") a.print_config = true;
    else if (arg == "--migrate-only") a.migrate_only = true;
    else if (arg == "-h" || arg == "--help") usage();
    else usage("unknown argument " + arg);
  }
  return a;
}

srv::Config load_config(const Args& a) {
  auto cfg = srv::default_config();
  if (a.config_file) srv::apply_file(cfg, *a.config_file);
  if (a.port) cfg.port = *a.port;
  if (a.db) cfg.db_conninfo = *a.db;
  if (a.engine_bin) cfg.engines.binary = *a.engine_bin;
  if (a.socket_dir) cfg.engines.socket_dir = *a.socket_dir;
  if (a.log_dir) cfg.engines.log_dir = *a.log_dir;
  if (a.runs_dir) cfg.engines.runs_dir = *a.runs_dir;
  if (a.web_root) cfg.web_root = *a.web_root;
  if (cfg.upload_dir.empty()) cfg.upload_dir = cfg.engines.runs_dir.parent_path() / "uploads";
  if (a.log_level) cfg.log_level = *a.log_level;
  if (a.model) cfg.model = *a.model;  // validate() rejects an unknown profile
  if (a.no_llm) cfg.engines.llm.enabled = false;
  if (a.no_aux) cfg.engines.aux.enabled = false;
  srv::validate(cfg);
  return cfg;
}

// Drogon logs through trantor; send those lines to the server's log.
void route_drogon_logs() {
  trantor::Logger::setLogLevel(trantor::Logger::kWarn);
  trantor::Logger::setOutputFunction(
      [](const char* msg, std::uint64_t len) {
        std::string line(msg, static_cast<std::size_t>(len));
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        log::warn("drogon: {}", line);
      },
      [] {});
}

}  // namespace

// Rings of servers that died without cleaning up (crash, SIGKILL):
// /dev/shm/doli-<pid>-llm whose pid no longer runs.
void remove_stale_rings() {
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator("/dev/shm", ec)) {
    const std::string name = e.path().filename().string();
    if (name.rfind("doli-", 0) != 0 || name.size() < 10 || name.compare(name.size() - 4, 4, "-llm") != 0) continue;
    const std::string digits = name.substr(5, name.size() - 9);
    if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos) continue;
    const pid_t pid = static_cast<pid_t>(std::stol(digits));
    if (pid == ::getpid() || ::kill(pid, 0) == 0 || errno == EPERM) continue;
    if (::shm_unlink(("/" + name).c_str()) == 0) log::info("telemetry: removed stale ring {}", name);
  }
}

int main(int argc, char** argv) {
#ifdef __GLIBC__
  // Memory goes back to the system (soak, plan M3.5). The server's large,
  // short-lived buffers (frame traces for replay and analytics, base64
  // images, big JSON replies) are freed on many threads; glibc keeps freed
  // arena memory, and its dynamic mmap threshold moves such buffers into the
  // arenas after the first one is freed. The 8-hour soak grew to 3.3 GB that
  // way, 97% of it free. A fixed threshold keeps big buffers in mmap (given
  // back on free), and a trim each minute (below) returns the arenas' free
  // pages.
  mallopt(M_MMAP_THRESHOLD, 256 * 1024);
  mallopt(M_TRIM_THRESHOLD, 4 * 1024 * 1024);
#endif
  const Args args = parse_args(argc, argv);
  srv::Config cfg;
  try {
    cfg = load_config(args);
  } catch (const srv::ConfigError& e) {
    std::cerr << "doli-server: " << e.what() << "\n";
    return 1;
  }
  if (!log::set_level(cfg.log_level)) {
    std::cerr << "doli-server: unknown log level " << cfg.log_level << "\n";
    return 1;
  }
  if (args.print_config) {
    std::cout << doli::json::dump(srv::to_json(cfg), {.sort_keys = false, .compact = false}) << "\n";
    return 0;
  }
  std::signal(SIGPIPE, SIG_IGN);

  const auto& bi = doli::build_info();
  log::info("doli-server {} ({}) starting", bi.version, bi.git_revision);

  // At boot PostgreSQL may still be starting: wait for it (up to
  // database.startup_wait_ms) instead of exiting into systemd's restart limit.
  std::unique_ptr<srv::db::PgConnection> first;
  for (const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg.db_startup_wait_ms);;) {
    try {
      first = std::make_unique<srv::db::PgConnection>(cfg.db_conninfo);
      break;
    } catch (const srv::db::PgError& e) {
      // Only a server that is not up yet is worth waiting for; a missing
      // database or a refused login will not fix itself.
      const std::string m = e.what();
      const bool not_up = m.find("No such file or directory") != std::string::npos ||
                          m.find("Connection refused") != std::string::npos ||
                          m.find("starting up") != std::string::npos ||
                          m.find("not yet accepting connections") != std::string::npos;
      if (!not_up || std::chrono::steady_clock::now() >= until) {
        log::error("db: {}", e.what());
        return 3;
      }
      static bool said = false;
      if (!std::exchange(said, true)) log::warn("db: waiting for PostgreSQL: {}", e.what());
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
  try {
    auto& pg = *first;
    const auto r = srv::db::migrate(pg, srv::db::builtin_migrations());
    log::info("db: schema version {} ({} migration(s) applied now)", r.schema_version, r.applied.size());
  } catch (const srv::db::PgError& e) {
    log::error("db: {}", e.what());
    return 3;
  }
  if (args.migrate_only) return 0;

  srv::SettingsStore settings(cfg.db_conninfo, cfg.profile());
  log::info("model: {} ({})", cfg.profile().label, cfg.model);
  try {
    settings.load();
  } catch (const srv::db::PgError& e) {
    log::error("db: settings: {}", e.what());
    return 3;
  }

  // The LLM engine publishes its frames in a ring named after this server
  // process, and starts in the configured context mode and telemetry rate.
  const std::string ring = "doli-" + std::to_string(::getpid()) + "-llm";
  remove_stale_rings();
  srv::Supervisor supervisor(cfg.engines);
  supervisor.get("llm")->set_args_provider([&settings, ring] {
    std::vector<std::string> extra = srv::llm_engine_args(settings.get(), settings.profile());
    extra.insert(extra.end(), {"--shm", ring});
    ::shm_unlink(("/" + ring).c_str());
    return extra;
  });

  srv::DeviceMonitor devices;
  if (!devices.available()) log::info("devices: {} (no GPU readings)", devices.error());
  srv::LiveFeed live(
      srv::LiveFeed::Source{
          ring,
          [&supervisor]() -> std::int64_t {
            const auto st = supervisor.get("llm")->status();
            return st.state == srv::EngineState::kReady ? st.pid : 0;
          },
          [&supervisor] {
            doli::json::Value e = doli::json::Object{};
            for (const char* role : {"llm", "aux"}) e.set(role, srv::to_string(supervisor.get(role)->status().state));
            return e;
          }},
      &devices, static_cast<int>(settings.get().at("telemetry").at("live_fps").as_int()));
  srv::Aggregator aggregator(cfg.db_conninfo);
  srv::GenerationQueue queue;
  srv::Serving serving;
  serving.config = cfg;
  serving.supervisor = &supervisor;
  serving.settings = &settings;
  serving.queue = &queue;
  serving.aggregator = &aggregator;
  serving.web = srv::make_curl_client();
  try {
    // Sandboxes of projects deleted while the server was down.
    srv::db::PgConnection c(cfg.db_conninfo);
    if (srv::sandbox_supported(c)) srv::gc_sandboxes(c);
    else log::info("tables: the database user lacks CREATEROLE; table_query is unavailable (deploy/postgres.md)");
  } catch (const srv::db::PgError& e) {
    log::warn("tables: sandbox cleanup: {}", e.what());
  }
  try {
    srv::db::PgConnection c(cfg.db_conninfo);
    srv::rag::maintain_vector_indexes(c);  // scheme per pgvector version; orphans
  } catch (const srv::db::PgError& e) {
    log::warn("retrieval: index cleanup: {}", e.what());
  }
  srv::rag::IngestWorker ingest(cfg.db_conninfo, &supervisor, &settings);
  try {
    srv::db::PgConnection c(cfg.db_conninfo);
    srv::eval::EvalRunner::fail_stale(c);
  } catch (const srv::db::PgError& e) {
    log::warn("eval: {}", e.what());
  }
  srv::eval::EvalRunner evals(serving, cfg.db_conninfo, &ingest);
  srv::RunRetention retention(cfg.db_conninfo, cfg.engines.runs_dir, cfg.run_retention_days);
  trantor::ConcurrentTaskQueue blocking(4, "doli-blocking");

  srv::AppContext ctx;
  ctx.config = cfg;
  ctx.supervisor = &supervisor;
  ctx.db = drogon::orm::DbClient::newPgClient(cfg.db_conninfo, static_cast<std::size_t>(cfg.db_connections));
  ctx.db->setTimeout(cfg.db_timeout_ms / 1000.0);
  ctx.serving = &serving;
  ctx.settings = &settings;
  ctx.live = &live;
  ctx.devices = &devices;
  ctx.blocking = &blocking;
  ctx.ingest = &ingest;
  ctx.evals = &evals;
  ctx.retention = &retention;

  supervisor.start();
  aggregator.start();
  queue.start();
  live.start();
  ingest.start();
  retention.start();

  route_drogon_logs();
  srv::register_health_routes(ctx);
  srv::register_chat_routes(ctx);
  srv::register_system_routes(ctx);
  srv::register_run_routes(ctx);
  srv::register_openai_routes(ctx);
  srv::register_project_routes(ctx);
  srv::register_document_routes(ctx);
  srv::register_eval_routes(ctx);
  srv::register_web_routes(ctx);
  srv::start_sse_keepalive();
#ifdef __GLIBC__
  drogon::app().getLoop()->runEvery(60.0, [&blocking] { blocking.runTaskInQueue([] { malloc_trim(0); }); });
#endif

  auto& app = drogon::app();
  const auto quit = [] {
    log::info("doli-server: stopping");
    drogon::app().quit();
  };
  app.setTermSignalHandler(quit);
  app.setIntSignalHandler(quit);
  app.addListener(cfg.host, static_cast<std::uint16_t>(cfg.port))
      .setThreadNum(static_cast<std::size_t>(cfg.http_threads))
      .setServerHeaderField("doli-server")
      .disableSession()
      .setClientMaxBodySize(64 * 1024 * 1024)
      .registerBeginningAdvice([&cfg] { log::info("http: listening on {}:{}", cfg.host, cfg.port); });
  app.run();

  // An evaluation run first (its turn is cancelled), then generation (a
  // running turn is cancelled and stored), then indexing and the readers,
  // then the engines.
  evals.stop();
  queue.stop();
  ingest.stop();
  live.stop();
  aggregator.stop();
  retention.stop();
  supervisor.stop();
  ::shm_unlink(("/" + ring).c_str());
  log::info("doli-server: stopped");
  return 0;
}
