// The starkinfo loader refuses a key of another keyVersion, or a malformed boundary list.
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>
#include <unistd.h>

#include "logger.hpp"
#include "stark_info.hpp"

namespace
{

void expectRejected(const std::string &json, const std::string &needle = "regenerate the setup")
{
    std::string path = testing::TempDir() + "old.starkinfo.json";
    std::ofstream(path) << json;
    // the logger writes to stdout once enabled; the death test reads stderr
    auto load = [&] {
        CPlusPlusLogging::Logger::getInstance()->enableConsoleLogging();
        dup2(2, 1);
        StarkInfo(path, false, false, true);
    };
    EXPECT_DEATH(load(), needle);
    std::remove(path.c_str());
}

TEST(StarkInfoKeyVersion, RejectsOldKey)
{
    expectRejected(R"({"nPublics": 0})");
    expectRejected(R"({"keyVersion": 1})");
}

TEST(StarkInfoBoundaries, RejectsMalformedBoundaries)
{
    const std::string head =
        R"({"keyVersion": 2, "nPublics": 0, "nConstants": 0, "nStages": 2, "qDeg": 1, "qDim": 3, "nConstraints": 1,
            "cExpId": 0, "starkStruct": {"nBits": 3, "nBitsExt": 4, "verificationHashType": "GL", "merkleTreeArity": 4,
            "transcriptArity": 4, "merkleTreeCustom": true, "lastLevelVerification": 0, "numQueries": 1,
            "logDomainSizes": [4]}, "boundaries": )";
    const std::string every = R"({"name": "everyRow"})";
    expectRejected(head + R"([{"name": "firstRow"}]})", "boundary 0 must be everyRow");
    expectRejected(head + "[" + every + R"(, {"name": "lastRow"}]})", "unknown boundary lastRow");
    expectRejected(head + R"(["everyRow"]})", "not an object with a name");
    expectRejected(head + "[" + every + R"(, {"name": "domain", "offsets": [0], "complement": false}]})", "no cycleBits");
    expectRejected(head + "[" + every + R"(, {"name": "domain", "cycleBits": 1, "offsets": [0]}]})", "no complement");
    expectRejected(head + "[" + every + R"(, {"name": "domain", "cycleBits": 4, "offsets": [0], "complement": false}]})",
                   "exceeds N");
    expectRejected(head + "[" + every + R"(, {"name": "domain", "cycleBits": 2, "offsets": [1, 1], "complement": false}]})",
                   "strictly increasing");
    expectRejected(head + "[" + every + R"(, {"name": "domain", "cycleBits": 2, "offsets": [4], "complement": false}]})",
                   "outside the cycle");
}

} // namespace
