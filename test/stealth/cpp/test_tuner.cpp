#include <gtest/gtest.h>
#include <stdlib.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "stealth/tune/registry.h"
#include "stealth/tune/tuner.h"

namespace stealth::tune {
namespace {

using kern::Cfg;

const OpKey kKey{Op::kMomentGemmFwd, 1024,         768, 512,
                 Layout::kKMajor,    DType::kFp32, 86};

void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

void must_not_run(const Cfg& cfg) {
    ADD_FAILURE() << "timed " << cfg_name(cfg);
}

// Stands in for a kernel: `fastest` takes 1 ms per run, every other Cfg 3 ms.
std::function<void(const Cfg&)> kernel_fastest_with(
    const std::string& fastest) {
    return [fastest](const Cfg& cfg) {
        sleep_ms(cfg_name(cfg) == fastest ? 1 : 3);
    };
}

class TunerTest : public ::testing::Test {
   protected:
    void SetUp() override {
        unsetenv("TAGI_TUNE");
        std::string path = ::testing::TempDir() + "tagi_tuner_XXXXXX";
        ASSERT_NE(mkdtemp(path.data()), nullptr);
        cache_dir_ = path;
    }

    void TearDown() override {
        unsetenv("TAGI_TUNE");
        std::filesystem::remove_all(cache_dir_);
    }

    std::filesystem::path cache_dir_;
};

TEST_F(TunerTest, PicksTheFastestCandidate) {
    for (const std::string fastest : {"64x32x8", "128x64x8_split4", "cublas"}) {
        OpKey key = kKey;
        key.M = static_cast<int>(fastest.size());  // a new key each time
        Tuner tuner(cache_dir_);
        EXPECT_EQ(cfg_name(tuner.pick(key, kernel_fastest_with(fastest))),
                  fastest);
    }
}

TEST_F(TunerTest, IgnoresASlowFirstRun) {
    std::set<std::string> seen;
    const auto run = [&](const Cfg& cfg) {
        const bool first_run = seen.insert(cfg_name(cfg)).second;
        const bool is_fastest = cfg_name(cfg) == "64x64x16";
        sleep_ms(is_fastest ? (first_run ? 30 : 1) : 3);
    };
    EXPECT_EQ(cfg_name(Tuner(cache_dir_).pick(kKey, run)), "64x64x16");
}

TEST_F(TunerTest, TimesAKeyOncePerProcess) {
    Tuner tuner(cache_dir_);
    tuner.pick(kKey, kernel_fastest_with("cublas"));
    EXPECT_EQ(cfg_name(tuner.pick(kKey, must_not_run)), "cublas");
}

TEST_F(TunerTest, LaterProcessReadsTheCacheFile) {
    Tuner(cache_dir_).pick(kKey, kernel_fastest_with("cublas"));
    OpKey other = kKey;
    other.op = Op::kMomentGemmBwdPar;
    Tuner(cache_dir_).pick(other, kernel_fastest_with("64x32x8"));

    EXPECT_TRUE(std::filesystem::exists(cache_dir_ / "sm86.json"));
    Tuner later(cache_dir_);
    EXPECT_EQ(cfg_name(later.pick(kKey, must_not_run)), "cublas");
    EXPECT_EQ(cfg_name(later.pick(other, must_not_run)), "64x32x8");
}

TEST_F(TunerTest, EveryKeyFieldSelectsItsOwnEntry) {
    std::vector<OpKey> keys(7, kKey);
    keys[0].op = Op::kMomentGemmBwdIn;
    keys[1].M++;
    keys[2].N++;
    keys[3].K++;
    keys[4].layout_b = Layout::kRowMajor;
    keys[5].sm = 80;
    keys[6].no_split_k = true;

    Tuner tuner(cache_dir_);
    tuner.pick(kKey, kernel_fastest_with("cublas"));
    for (size_t i = 0; i < keys.size(); i++) {
        EXPECT_EQ(cfg_name(tuner.pick(keys[i], kernel_fastest_with("64x32x8"))),
                  "64x32x8")
            << "key " << i;
    }
}

TEST_F(TunerTest, RetimesWhenTheCacheIsFromAnotherRegistry) {
    Tuner(cache_dir_).pick(kKey, kernel_fastest_with("cublas"));
    const auto path = cache_dir_ / "sm86.json";
    std::string text;
    {
        std::ifstream in(path);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    // As if 64x32x8 had been added after this file was written.
    const std::string added = " 64x32x8 ";
    const size_t at = text.find(added);
    ASSERT_NE(at, std::string::npos);
    std::ofstream(path) << text.replace(at, added.size(), " ");

    EXPECT_EQ(
        cfg_name(Tuner(cache_dir_).pick(kKey, kernel_fastest_with("64x32x8"))),
        "64x32x8");
}

TEST_F(TunerTest, OffReturnsTheDefaultWithoutTiming) {
    Tuner(cache_dir_).pick(kKey, kernel_fastest_with("cublas"));
    setenv("TAGI_TUNE", "off", 1);
    EXPECT_EQ(cfg_name(Tuner(cache_dir_).pick(kKey, must_not_run)),
              cfg_name(Cfg{}));

    const auto unused_dir = cache_dir_ / "unused";
    Tuner(unused_dir).pick(kKey, must_not_run);
    EXPECT_FALSE(std::filesystem::exists(unused_dir));
}

TEST_F(TunerTest, NoSplitKOnlyTimesUnsplitCuteCfgs) {
    OpKey key = kKey;
    key.no_split_k = true;
    std::set<std::string> timed;
    Tuner(cache_dir_).pick(key, [&](const Cfg& cfg) {
        timed.insert(cfg_name(cfg));
    });
    EXPECT_EQ(timed, (std::set<std::string>{"128x128x8", "128x64x8", "64x64x16",
                                            "64x32x8"}));
}

TEST_F(TunerTest, UnwritableCacheStillPicks) {
    std::ofstream(cache_dir_ / "file") << "";
    Tuner tuner(cache_dir_ / "file" / "below_a_file");
    EXPECT_EQ(cfg_name(tuner.pick(kKey, kernel_fastest_with("cublas"))),
              "cublas");
    EXPECT_EQ(cfg_name(tuner.pick(kKey, must_not_run)), "cublas");
}

}  // namespace
}  // namespace stealth::tune
