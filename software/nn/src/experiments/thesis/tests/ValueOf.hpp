/// @file ValueOf.hpp
/// @brief Reads an optional in a test; an empty one ends the test with an exception instead of
/// undefined behaviour.
#pragma once

#include <optional>
#include <stdexcept>

namespace thesis::test
{
template <typename T>
auto value_of(const std::optional<T>& field) -> const T&
{
    if (!field) throw std::runtime_error("the optional this test reads is empty");
    return *field;
}
} // namespace thesis::test
