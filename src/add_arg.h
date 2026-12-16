// NOLINT(build/header_guard)

// C/C++
#include <map>
#include <string>

// The C++ type of a `map[string,string]` option row. ADD_ARG and ADD_OPTION
// take the type as a macro argument, and a comma inside it would split that
// argument, so such a row names this alias instead. It is at global scope
// because the generated Python bindings expand ADD_OPTION outside namespace
// snap. This header has no include guard on purpose: its users #undef ADD_ARG
// and include it again, so only the alias is guarded.
#ifndef SNAP_OPTION_STRING_MAP
#define SNAP_OPTION_STRING_MAP
using OptionStringMap = std::map<std::string, std::string>;
#endif

#ifdef __CUDACC__
#define DISPATCH_MACRO __host__ __device__
#else
#define DISPATCH_MACRO
#endif

#define ADD_ARG(T, name)                                                       \
 public:                                                                       \
  inline auto name(const T& new_##name) -> decltype(*this) { /* NOLINT */      \
    this->name##_ = new_##name;                                                \
    return *this;                                                              \
  }                                                                            \
  inline auto name(T&& new_##name) -> decltype(*this) { /* NOLINT */           \
    this->name##_ = std::move(new_##name);                                     \
    return *this;                                                              \
  }                                                                            \
  DISPATCH_MACRO                                                               \
  inline const T& name() const noexcept { /* NOLINT */ return this->name##_; } \
  DISPATCH_MACRO                                                               \
  inline T& name() noexcept { /* NOLINT */ return this->name##_; }             \
                                                                               \
 private:                                                                      \
  T name##_ /* NOLINT */
