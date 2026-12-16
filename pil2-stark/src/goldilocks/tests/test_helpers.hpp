#ifndef TEST_HELPERS_HPP
#define TEST_HELPERS_HPP

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include <cstring>

#include "../src/goldilocks_base_field.hpp"
#include "../src/goldilocks_tooling.hpp"
#include "../src/ntt_goldilocks.hpp"

#ifdef __AVX2__
#include <immintrin.h>
#endif

#endif // TEST_HELPERS_HPP
