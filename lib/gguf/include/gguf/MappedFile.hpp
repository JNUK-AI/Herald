#pragma once

#include "gguf/Types.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <string_view>

namespace Gguf {

/// @brief Move-only RAII wrapper over a read-only POSIX `mmap` file mapping (`REQ-009`, `GGUF-002`).
/// @details Uses direct POSIX syscalls (`open`, `fstat`, `mmap`, `munmap`) with zero third-party
///          libraries (`REQ-007`, `POSIX.1-2017`). Ensures `munmap` is always invoked on scope exit
///          (`ClosedUnmappedInv` in `lib/gguf/model/GgufLoader.tla`).
class MappedFile {
public:
    /// @brief Opens `path` read-only and maps its full contents with `PROT_READ | MAP_PRIVATE`.
    /// @details Rejects empty files (`EmptyFile`) and propagates POSIX failures as `IoError`.
    /// @param[in] path Null-terminated-compatible filesystem path view.
    /// @return Owned `MappedFile` handle on success, or `ErrorCode`.
    /// @throws std::bad_alloc if copying `path` into a null-terminated `std::string` fails.
    [[nodiscard]] static std::expected<MappedFile, ErrorCode> openReadOnly(std::string_view path);

    /// @brief Unmaps the file mapping if active (`ClosedUnmappedInv`).
    /// @throws None (noexcept).
    ~MappedFile() noexcept;

    /// @brief Deleted copy constructor (mapping owns unique OS descriptor).
    MappedFile(const MappedFile&) = delete;
    /// @brief Deleted copy assignment operator (mapping owns unique OS descriptor).
    MappedFile& operator=(const MappedFile&) = delete;

    /// @brief Transfers ownership of the mapping from `other`.
    /// @param[in,out] other Source mapping (left empty after move).
    /// @throws None (noexcept).
    MappedFile(MappedFile&& other) noexcept;

    /// @brief Replaces this mapping with `other`, unmapping any previous region first.
    /// @param[in,out] other Source mapping (left empty after move).
    /// @return Reference to `*this`.
    /// @throws None (noexcept).
    MappedFile& operator=(MappedFile&& other) noexcept;

    /// @brief Returns a read-only byte span over the mapped file contents.
    /// @return Mapped byte span (empty if moved-from).
    /// @throws None (noexcept).
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept;

    /// @brief Returns the size of the mapped region in bytes.
    /// @return Mapping byte length.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t size() const noexcept { return m_size; }

private:
    /// @brief Constructs a `MappedFile` owning an active mapping.
    /// @param[in] data Pointer returned by `mmap`.
    /// @param[in] size Byte length of the mapping.
    /// @throws None (noexcept).
    MappedFile(void* data, std::size_t size) noexcept
        : m_data(data)
        , m_size(size)
    {
    }

    void* m_data { nullptr }; ///< Pointer to the `mmap` region, or `nullptr` if unmapped.
    std::size_t m_size { 0 }; ///< Length of the mapped region in bytes.
};

} // namespace Gguf
