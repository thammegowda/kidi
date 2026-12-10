#include "kidi/agent/tools/workspace.h"

#include <gtest/gtest.h>
#include <liteapp/process/jobs.h>

#include <algorithm>
#include <fstream>
#include <future>
#include <iterator>
#include <thread>

#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kidi::agent::tools {
namespace {

class AgentWorkspace : public testing::Test {
protected:
    std::filesystem::path root_;
    std::filesystem::path outside_;
    std::vector<Tool> tools_;
    std::shared_ptr<liteapp::process::Jobs> jobs_;

    auto SetUp() -> void override {
#if defined(__unix__) || defined(__APPLE__)
        std::string pattern = (std::filesystem::temp_directory_path() / "kidi-agent-test-XXXXXX").string();
        const auto* path = ::mkdtemp(pattern.data());
        ASSERT_NE(path, nullptr);
        root_ = path;
        outside_ = root_ / "outside";
        std::filesystem::create_directory(outside_);
        std::filesystem::create_directory(root_ / "workspace");
        auto opened = open_workspace_tools(root_ / "workspace", {.max_file_bytes = 1024, .max_directory_entries = 4});
        ASSERT_TRUE(opened) << opened.error().message;
        tools_ = std::move(opened->tools);
        jobs_ = std::move(opened->jobs);
#else
        GTEST_SKIP() << "POSIX workspace APIs required";
#endif
    }

    auto TearDown() -> void override {
        tools_.clear();
        jobs_.reset();
        if (!root_.empty()) std::filesystem::remove_all(root_);
    }

    auto invoke_raw(std::string_view name, const Json& args, std::stop_token stop = {}) -> Result<ToolOutput> {
        for (const auto& tool : tools_)
            if (tool.spec.name == name) return tool.invoke(args, stop);
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "missing test tool"});
    }

    auto invoke(std::string_view name, const Json& args, std::stop_token stop = {}) -> Result<std::string> {
        auto result = invoke_raw(name, args, stop);
        if (!result) return std::unexpected(result.error());
        return std::move(result->text);
    }
};

TEST_F(AgentWorkspace, CreateReadList) {
    ASSERT_TRUE(invoke("make_directory", {{"path", "src"}}));
    ASSERT_TRUE(invoke("write_file", {{"path", "src/main.cpp"}, {"content", "int main() {}\n"}}));
    const auto read = invoke("read_file", {{"path", "./src/main.cpp"}});
    ASSERT_TRUE(read) << read.error().message;
    EXPECT_EQ(*read, "int main() {}\n");
    const auto list = invoke("list_files", {{"path", "src"}});
    ASSERT_TRUE(list);
    EXPECT_EQ(Json::parse(*list), Json::array({"main.cpp"}));
}

TEST_F(AgentWorkspace, EditFileReplacesUniqueMatchOnly) {
    ASSERT_TRUE(invoke("write_file", {{"path", "app.txt"}, {"content", "alpha\nbeta\nalpha\naaa\n"}}));
    ASSERT_TRUE(invoke("edit_file", {{"path", "app.txt"}, {"old_text", "beta"}, {"new_text", "BETA"}}));
    const auto updated = invoke("read_file", {{"path", "app.txt"}});
    ASSERT_TRUE(updated);
    EXPECT_EQ(*updated, "alpha\nBETA\nalpha\naaa\n");
    EXPECT_FALSE(invoke("edit_file", {{"path", "app.txt"}, {"old_text", "alpha"}, {"new_text", "ALPHA"}}));
    EXPECT_FALSE(invoke("edit_file", {{"path", "app.txt"}, {"old_text", "aa"}, {"new_text", "AA"}}));
    EXPECT_FALSE(invoke("edit_file", {{"path", "app.txt"}, {"old_text", "missing"}, {"new_text", "x"}}));
    EXPECT_FALSE(invoke("edit_file", {{"path", "app.txt"}, {"old_text", ""}, {"new_text", "x"}}));
}

TEST_F(AgentWorkspace, EditFileHandlesFilesBeyondWriteLimit) {
    // The fixture caps write_file and read pages at 1024 bytes; edit_file uses its larger limit.
    const std::string large = std::string(2000, 'x') + "\nneedle\n";
    std::ofstream(root_ / "workspace" / "large.txt") << large;
    ASSERT_TRUE(invoke("edit_file", {{"path", "large.txt"}, {"old_text", "needle"}, {"new_text", "NEEDLE"}}));
    std::ifstream in(root_ / "workspace" / "large.txt");
    const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_EQ(content, std::string(2000, 'x') + "\nNEEDLE\n");
    EXPECT_FALSE(invoke("write_file", {{"path", "large.txt"}, {"content", large}}));

    auto bounded = open_workspace_tools(root_ / "workspace", {.max_file_bytes = 1024, .max_edit_file_bytes = 1500});
    ASSERT_TRUE(bounded) << bounded.error().message;
    const auto edit = std::ranges::find(bounded->tools, "edit_file", [](const Tool& tool) { return tool.spec.name; });
    ASSERT_NE(edit, bounded->tools.end());
    EXPECT_FALSE(edit->invoke({{"path", "large.txt"}, {"old_text", "NEEDLE"}, {"new_text", "needle"}}, {}));
}

TEST_F(AgentWorkspace, WriteFileAppendBuildsFileInChunks) {
    // append=true creates a missing file, appends to an existing one, and allows growing beyond max_file_bytes.
    const auto first = invoke("write_file", {{"path", "chunked.txt"}, {"content", "part1\n"}, {"append", true}});
    ASSERT_TRUE(first) << first.error().message;
    EXPECT_EQ(Json::parse(*first)["total_bytes"], 6);

    const auto second = invoke("write_file", {{"path", "chunked.txt"}, {"content", "part2\n"}, {"append", true}});
    ASSERT_TRUE(second) << second.error().message;
    EXPECT_EQ(Json::parse(*second)["written_bytes"], 6);
    EXPECT_EQ(Json::parse(*second)["total_bytes"], 12);
    const auto read = invoke("read_file", {{"path", "chunked.txt"}});
    ASSERT_TRUE(read);
    EXPECT_EQ(*read, "part1\npart2\n");

    // Non-boolean append is rejected.
    EXPECT_FALSE(invoke("write_file", {{"path", "chunked.txt"}, {"content", "x"}, {"append", "yes"}}));

    // Appending 700-byte chunks grows past max_file_bytes (1024) up to max_edit_file_bytes, while a single >1024 chunk
    // is rejected.
    const std::string chunk(700, 'a');
    ASSERT_TRUE(invoke("write_file", {{"path", "grow.txt"}, {"content", chunk}}));
    ASSERT_TRUE(invoke("write_file", {{"path", "grow.txt"}, {"content", chunk}, {"append", true}}));
    std::ifstream in(root_ / "workspace" / "grow.txt");
    const std::string combined((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_EQ(combined.size(), 1400);
    EXPECT_FALSE(invoke("write_file", {{"path", "grow.txt"}, {"content", std::string(1025, 'b')}, {"append", true}}));
}

TEST_F(AgentWorkspace, RunCommand) {
    ASSERT_TRUE(invoke("write_file", {{"path", "a.txt"}, {"content", "hello"}}));
    const auto run = invoke("run_command", {{"command", "cat a.txt; echo err >&2; exit 3"}});
    ASSERT_TRUE(run) << run.error().message;
    const auto result = Json::parse(*run);
    EXPECT_EQ(result["exit_code"], 3);
    EXPECT_EQ(result["output"], "helloerr\n");
    EXPECT_FALSE(invoke("run_command", {{"command", ""}}));

    auto opened = open_workspace_tools(root_ / "workspace",
                                       {.max_command_output = 4, .command_timeout = std::chrono::milliseconds(300)});
    ASSERT_TRUE(opened);
    const auto& command =
        *std::ranges::find(opened->tools, "run_command", [](const Tool& tool) { return tool.spec.name; });
    const auto& read_job =
        *std::ranges::find(opened->tools, "job_output", [](const Tool& tool) { return tool.spec.name; });
    const auto limited = Json::parse(command.invoke({{"command", "printf 123456; sleep 5"}}, {})->text);
    EXPECT_EQ(limited["output"], "1234");
    EXPECT_TRUE(limited["truncated"] && limited["timed_out"]);
    const auto full = Json::parse(read_job.invoke({{"job_id", limited["job_id"]}, {"offset", 0}}, {})->text);
    EXPECT_EQ(full["output"], "123456");
}

TEST_F(AgentWorkspace, BackgroundJobsCanBeReadListedAndStopped) {
    auto started = invoke("run_command", {{"command", "printf ready; sleep 30"}, {"background", true}});
    ASSERT_TRUE(started) << started.error().message;
    auto job = Json::parse(*started);
    const auto id = job["job_id"].get<int>();
    auto output = invoke("job_output", {{"job_id", id}, {"offset", job["next_offset"]}, {"wait_ms", 1000}});
    ASSERT_TRUE(output) << output.error().message;
    job["output"] = job["output"].get<std::string>() + Json::parse(*output)["output"].get<std::string>();
    EXPECT_EQ(job["output"], "ready");
    EXPECT_TRUE(Json::parse(*output)["running"]);
    // Omitting job_id lists this session's jobs.
    auto listed = invoke("job_output", Json::object());
    ASSERT_TRUE(listed);
    EXPECT_EQ(Json::parse(*listed)[0]["job_id"], id);
    EXPECT_EQ(Json::parse(*listed)[0]["command"], "printf ready; sleep 30");
    EXPECT_EQ(Json::parse(*listed)[0]["total_bytes"], 5);
    ASSERT_TRUE(invoke("job_stop", {{"job_id", id}}));
    auto stopped = invoke("job_output", {{"job_id", id}});
    ASSERT_TRUE(stopped);
    EXPECT_FALSE(Json::parse(*stopped)["running"]);
    EXPECT_FALSE(invoke("job_stop", {{"job_id", id}}));
}

TEST_F(AgentWorkspace, JobOutputAndStopSkipApprovalButHideInReadOnly) {
    int approvals = 0;
    Callbacks callbacks{.approve = [&](const ToolSpec& spec, const ToolCall&) -> Result<bool> {
        ++approvals;
        return spec.name == "run_command";
    }};
    RunOptions options;
    options.permissions.read = Access::ALLOW;
    options.permissions.execute = Access::ASK;
    int step = 0;
    Provider provider = [&](std::span<const Message> messages, std::span<const ToolSpec> specs,
                            std::stop_token) -> Result<Message> {
        ++step;
        if (step == 1) {
            EXPECT_TRUE(std::ranges::any_of(specs, [](const ToolSpec& s) { return s.name == "job_output"; }));
            return Message{
                .role = Role::ASSISTANT,
                .tool_calls = {{"c1", "run_command", {{"command", "printf hi; sleep 30"}, {"background", true}}}}};
        }
        if (step == 2) {
            const auto job = Json::parse(messages.back().content);
            return Message{.role = Role::ASSISTANT,
                           .tool_calls = {{"c2", "job_output", {{"job_id", job["job_id"]}, {"wait_ms", 500}}},
                                          {"c3", "job_stop", {{"job_id", job["job_id"]}}}}};
        }
        return Message{.role = Role::ASSISTANT, .content = "done"};
    };
    std::vector<Message> history;
    auto turn = run_turn(provider, tools_, history, "start and stop", options, callbacks);
    ASSERT_TRUE(turn) << turn.error().message;
    EXPECT_EQ(approvals, 1) << "only run_command should prompt; job_output and job_stop must not";

    // In read-only mode (execute == DENY), job_output and job_stop are hidden from the model.
    options.permissions.execute = Access::DENY;
    Provider readonly_provider = [&](std::span<const Message>, std::span<const ToolSpec> specs,
                                     std::stop_token) -> Result<Message> {
        for (const auto& spec : specs) {
            EXPECT_NE(spec.name, "run_command");
            EXPECT_NE(spec.name, "job_output");
            EXPECT_NE(spec.name, "job_stop");
        }
        return Message{.role = Role::ASSISTANT, .content = "ok"};
    };
    std::vector<Message> ro_history;
    ASSERT_TRUE(run_turn(readonly_provider, tools_, ro_history, "check", options));
}

TEST_F(AgentWorkspace, ForegroundCommandCanBeBackgroundedViaYield) {
    ASSERT_TRUE(jobs_);
    EXPECT_FALSE(jobs_->yield_foreground()) << "yield_foreground returns false when no foreground command is waiting";
    const auto tool = std::ranges::find(tools_, "run_command", [](const Tool& item) { return item.spec.name; });
    ASSERT_NE(tool, tools_.end());
    std::stop_source stop;
    auto result =
        std::async(std::launch::async, [&] { return tool->invoke({{"command", "sleep 30"}}, stop.get_token()); });
    bool requested = false;
    for (int attempt = 0; attempt < 100 && !requested; ++attempt) {
        requested = jobs_->yield_foreground();
        if (!requested) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!requested) stop.request_stop();
    ASSERT_TRUE(requested);
    ASSERT_EQ(result.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    auto output = result.get();
    ASSERT_TRUE(output) << output.error().message;
    const auto job = Json::parse(output->text);
    EXPECT_TRUE(job["backgrounded"]);
    EXPECT_TRUE(job["running"]);
    ASSERT_TRUE(invoke("job_stop", {{"job_id", job["job_id"]}}));
}

TEST_F(AgentWorkspace, StopSendsSigtermBeforeSigkill) {
    auto opened =
        open_workspace_tools(root_ / "workspace", {.job_options = {.stop_grace = std::chrono::milliseconds(500)}});
    ASSERT_TRUE(opened);
    auto id = opened->jobs->start(
        {.arguments = {"/bin/sh", "-c", "trap 'printf cleaned > cleaned.txt; exit 0' TERM; printf ready; sleep 30"}});
    ASSERT_TRUE(id);
    auto ready = opened->jobs->read_output(*id, {.max_bytes = 64, .wait = std::chrono::milliseconds(1000)});
    ASSERT_TRUE(ready);
    ASSERT_EQ(ready->text, "ready");
    ASSERT_TRUE(opened->jobs->stop(*id));
    std::ifstream cleaned(root_ / "workspace" / "cleaned.txt");
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>(cleaned), {}), "cleaned");
}

TEST_F(AgentWorkspace, LogCapStopsNoisyJobAndEvictsOldExitedJobs) {
    auto opened = open_workspace_tools(
        root_ / "workspace",
        {.job_options = {.max_exited_jobs = 2, .max_log_bytes = 2048, .stop_grace = std::chrono::milliseconds(100)}});
    ASSERT_TRUE(opened);
    const auto& run = *std::ranges::find(opened->tools, "run_command", [](const Tool& tool) { return tool.spec.name; });
    const auto noisy =
        Json::parse(run.invoke({{"command", "while true; do printf '0123456789abcdef0123456789abcdef'; done"},
                                {"timeout_ms", 2000}},
                               {})
                        ->text);
    EXPECT_TRUE(noisy["log_limit"]);
    EXPECT_FALSE(noisy["running"]);

    std::vector<std::filesystem::path> log_paths;
    for (int i = 0; i < 4; ++i) {
        auto id = opened->jobs->start({.arguments = {"/bin/sh", "-c", "printf ok"}});
        ASSERT_TRUE(id);
        auto out = opened->jobs->read_output(*id, {.max_bytes = 64, .wait = std::chrono::milliseconds(1000)});
        ASSERT_TRUE(out);
        log_paths.push_back(out->job.log_path);
    }
    auto listed = opened->jobs->list();
    ASSERT_TRUE(listed);
    EXPECT_LE(listed->size(), 2u);
    EXPECT_FALSE(std::filesystem::exists(log_paths.front()));
}

TEST_F(AgentWorkspace, DestroyingOneSessionLeavesAnotherSessionsJobRunning) {
    auto session_a = open_workspace_tools(root_ / "workspace");
    auto session_b = open_workspace_tools(root_ / "workspace");
    ASSERT_TRUE(session_a && session_b);
    auto id_a = session_a->jobs->start({.arguments = {"/bin/sh", "-c", "echo $$; exec sleep 30"}});
    auto id_b = session_b->jobs->start({.arguments = {"/bin/sh", "-c", "echo $$; exec sleep 30"}});
    ASSERT_TRUE(id_a && id_b);
    auto out_a = session_a->jobs->read_output(*id_a, {.max_bytes = 64, .wait = std::chrono::milliseconds(1000)});
    auto out_b = session_b->jobs->read_output(*id_b, {.max_bytes = 64, .wait = std::chrono::milliseconds(1000)});
    ASSERT_TRUE(out_a && out_b);
    const auto pid_a = static_cast<pid_t>(std::stoi(out_a->text));
    const auto pid_b = static_cast<pid_t>(std::stoi(out_b->text));
    const auto log_a = out_a->job.log_path;

    session_a->tools.clear();
    session_a->jobs.reset();
    EXPECT_EQ(::kill(pid_a, 0), -1);
    EXPECT_EQ(errno, ESRCH);
    EXPECT_FALSE(std::filesystem::exists(log_a));
    EXPECT_EQ(::kill(pid_b, 0), 0) << "destroying session A must not kill session B's job";
    session_b->tools.clear();
    session_b->jobs.reset();
    EXPECT_EQ(::kill(pid_b, 0), -1);
}

TEST_F(AgentWorkspace, RegistryFromYaml) {
    std::ofstream(root_ / "agent.yaml") << R"(
version: 1
prompts: {system: "Inspect only"}
tools:
  - name: inspect
    handler: read_file
    description: Inspect a source file.
    parameters:
      type: object
      properties:
        path: {type: string}
      required: [path]
)";
    auto config = load_agent_config(root_ / "agent.yaml");
    ASSERT_TRUE(config) << config.error().message;
    auto tools = workspace_tools(root_ / "workspace", *config);
    ASSERT_TRUE(tools) << tools.error().message;
    ASSERT_EQ(tools->size(), 1);
    EXPECT_EQ(tools->front().spec.name, "inspect");
    EXPECT_EQ(tools->front().capability, Capability::READ);
    std::ofstream(root_ / "workspace" / "file") << "hello";
    auto result = tools->front().invoke({{"path", "file"}}, {});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->text, "hello");
    config->tools.front().handler = "unregistered";
    EXPECT_FALSE(workspace_tools(root_ / "workspace", *config));
}

TEST_F(AgentWorkspace, RejectsUnsafePaths) {
    for (const auto& path : {"../outside/secret", "/etc/passwd", "src/../../secret", ".git/config", "./.GIT/config",
                             "src/.git", ".kidi-agent-reserved", ".", ""}) {
        SCOPED_TRACE(path);
        EXPECT_FALSE(invoke("read_file", {{"path", path}}));
        EXPECT_FALSE(invoke("write_file", {{"path", path}, {"content", "bad"}}));
        EXPECT_FALSE(invoke("make_directory", {{"path", path}}));
    }
    EXPECT_FALSE(invoke("read_file", {{"path", std::string("a\0b", 3)}}));
}

TEST_F(AgentWorkspace, RejectsSymlinks) {
    std::ofstream(outside_ / "secret") << "private";
    std::filesystem::create_directory_symlink(outside_, root_ / "workspace" / "link");
    std::filesystem::create_symlink(outside_ / "secret", root_ / "workspace" / "file");
    for (const auto& path : {"link/secret", "file"}) {
        EXPECT_FALSE(invoke("read_file", {{"path", path}}));
        EXPECT_FALSE(invoke("write_file", {{"path", path}, {"content", "bad"}}));
    }
    EXPECT_FALSE(invoke("make_directory", {{"path", "link/new"}}));
    EXPECT_FALSE(invoke("list_files", {{"path", "link"}}));
    std::string content;
    std::ifstream(outside_ / "secret") >> content;
    EXPECT_EQ(content, "private");
}

TEST_F(AgentWorkspace, ReplacesHardLink) {
    std::ofstream(outside_ / "original") << "untouched";
    std::filesystem::create_hard_link(outside_ / "original", root_ / "workspace" / "alias");
    ASSERT_TRUE(invoke("write_file", {{"path", "alias"}, {"content", "new"}}));
    std::string content;
    std::ifstream(outside_ / "original") >> content;
    EXPECT_EQ(content, "untouched");
    EXPECT_EQ(*invoke("read_file", {{"path", "alias"}}), "new");
}

TEST_F(AgentWorkspace, BoundsAndBadArguments) {
    std::ofstream(root_ / "workspace" / "large") << std::string(1025, 'x');
    const auto page = invoke("read_file", {{"path", "large"}});
    ASSERT_TRUE(page);
    EXPECT_EQ(Json::parse(*page)["content"].get<std::string>().size(), 1024);
    EXPECT_EQ(Json::parse(*page)["next_offset"], 1024);
    const auto last = invoke("read_file", {{"path", "large"}, {"offset", 1024}});
    ASSERT_TRUE(last);
    EXPECT_EQ(Json::parse(*last)["content"], "x");
    EXPECT_TRUE(Json::parse(*last)["next_offset"].is_null());
    EXPECT_FALSE(invoke("write_file", {{"path", "small"}, {"content", std::string(1025, 'x')}}));
    EXPECT_FALSE(std::filesystem::exists(root_ / "workspace" / "small"));
    EXPECT_FALSE(invoke("write_file", {{"path", 1}, {"content", "x"}}));
    EXPECT_FALSE(invoke("write_file", {{"path", "file"}}));
    EXPECT_FALSE(invoke("read_file", Json::array()));
    EXPECT_FALSE(invoke("write_file", {{"path", "missing/file"}, {"content", "x"}}));
    EXPECT_FALSE(invoke("read_file", {{"path", "missing"}}));
}

TEST_F(AgentWorkspace, PagedReadPreservesUtf8AndRejectsBadRanges) {
    std::string text;
    for (int i = 0; i < 400; ++i) text += "\xe2\x82\xac\n";
    std::ofstream(root_ / "workspace" / "text") << text;
    std::string actual;
    std::size_t offset = 0;
    for (;;) {
        const auto result = invoke("read_file", {{"path", "text"}, {"offset", offset}, {"max_bytes", 5}});
        ASSERT_TRUE(result) << result.error().message;
        const auto page = Json::parse(*result);
        const auto content = page["content"].get<std::string>();
        EXPECT_LE(content.size(), 5);
        EXPECT_EQ(page["offset"], offset);
        EXPECT_EQ(page["total_bytes"], text.size());
        actual += content;
        if (page["next_offset"].is_null()) break;
        const auto next = page["next_offset"].get<std::size_t>();
        ASSERT_GT(next, offset);
        offset = next;
    }
    EXPECT_EQ(actual, text);
    const auto eof = invoke("read_file", {{"path", "text"}, {"offset", text.size()}});
    ASSERT_TRUE(eof);
    EXPECT_EQ(Json::parse(*eof)["content"], "");
    EXPECT_TRUE(Json::parse(*eof)["next_offset"].is_null());
    for (const auto& args :
         {Json{{"offset", -1}}, Json{{"offset", 1.5}}, Json{{"offset", text.size() + 1}}, Json{{"offset", 1}},
          Json{{"max_bytes", 0}}, Json{{"max_bytes", 1025}}, Json{{"max_bytes", 1}}, Json{{"max_bytes", "4"}}}) {
        auto request = args;
        request["path"] = "text";
        EXPECT_FALSE(invoke("read_file", request)) << request;
    }
}

TEST_F(AgentWorkspace, DefaultReadPageBoundsLargeToolOutput) {
    std::ofstream(root_ / "workspace" / "large") << std::string(70000, 'x');
    auto tools = workspace_tools(root_ / "workspace");
    ASSERT_TRUE(tools);
    tools_ = std::move(*tools);
    const auto result = invoke("read_file", {{"path", "large"}});
    ASSERT_TRUE(result) << result.error().message;
    const auto page = Json::parse(*result);
    EXPECT_EQ(page["content"].get<std::string>().size(), 4096);
    EXPECT_EQ(page["next_offset"], 4096);
    EXPECT_EQ(page["total_bytes"], 70000);
}

TEST_F(AgentWorkspace, MetadataAndCancellation) {
    std::filesystem::create_directory(root_ / "workspace" / ".git");
    std::ofstream(root_ / "workspace" / ".git" / "config") << "metadata";
    EXPECT_FALSE(invoke("read_file", {{"path", ".git/config"}}));
    EXPECT_FALSE(invoke("write_file", {{"path", ".git/config"}, {"content", "changed"}}));
    const auto list = invoke("list_files", {{"path", "."}});
    ASSERT_TRUE(list);
    EXPECT_TRUE(Json::parse(*list).empty());
    std::ofstream(root_ / "workspace" / "file") << "original";
    std::stop_source source;
    source.request_stop();
    EXPECT_FALSE(invoke("write_file", {{"path", "file"}, {"content", "changed"}}, source.get_token()));
    EXPECT_EQ(*invoke("read_file", {{"path", "file"}}), "original");
    EXPECT_EQ(Json::parse(*invoke("list_files", {{"path", "."}})).size(), 1);
}

TEST_F(AgentWorkspace, RejectsSpecialAndBinary) {
#if defined(__unix__) || defined(__APPLE__)
    ASSERT_EQ(::mkfifo((root_ / "workspace" / "pipe").c_str(), 0600), 0);
    EXPECT_FALSE(invoke("read_file", {{"path", "pipe"}}));
    EXPECT_FALSE(invoke("write_file", {{"path", "pipe"}, {"content", "x"}}));
#endif
    std::ofstream(root_ / "workspace" / "binary") << std::string("\xff\0", 2);
    EXPECT_FALSE(invoke("read_file", {{"path", "binary"}}));
    EXPECT_FALSE(invoke("write_file", {{"path", "new"}, {"content", std::string("\xff", 1)}}));
    EXPECT_FALSE(invoke("write_file", {{"path", "new"}, {"content", std::string("a\0b", 3)}}));
    EXPECT_FALSE(std::filesystem::exists(root_ / "workspace" / "new"));
}

TEST_F(AgentWorkspace, LimitsDirectory) {
    for (int i = 0; i < 5; ++i) std::ofstream(root_ / "workspace" / std::to_string(i)) << "x";
    EXPECT_FALSE(invoke("list_files", {{"path", "."}}));
}

TEST_F(AgentWorkspace, ReadFileReturnsPngAndJpegImages) {
    const std::string png("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", 16);
    {
        std::ofstream out(root_ / "workspace" / "shot.png", std::ios::binary);
        out.write(png.data(), static_cast<std::streamsize>(png.size()));
    }
    auto image = invoke_raw("read_file", {{"path", "shot.png"}});
    ASSERT_TRUE(image) << image.error().message;
    ASSERT_EQ(image->images.size(), 1u);
    EXPECT_TRUE(image->images[0].starts_with("data:image/png;base64,"));

    std::ofstream(root_ / "workspace" / "fake.png", std::ios::binary) << "not a png";
    EXPECT_FALSE(invoke_raw("read_file", {{"path", "fake.png"}}));

    {
        std::ofstream big(root_ / "workspace" / "huge.png", std::ios::binary);
        big.write(png.data(), static_cast<std::streamsize>(png.size()));
        big << std::string(2 * 1024 * 1024 + 1, '\0');
    }
    EXPECT_FALSE(invoke_raw("read_file", {{"path", "huge.png"}}));
}

} // namespace
} // namespace kidi::agent::tools
