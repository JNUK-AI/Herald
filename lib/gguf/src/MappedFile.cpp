// REQ-007, REQ-009, REQ-010, REQ-011 / GGUF-002.
#include "gguf/MappedFile.hpp"

#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace Gguf {

std::expected<MappedFile, ErrorCode> MappedFile::openReadOnly(std::string_view path)
{
    std::string pathStr(path);
    const int fd = ::open(pathStr.c_str(), O_RDONLY);
    if (fd < 0)
        return std::unexpected(ErrorCode::IoError);

    struct stat st { };
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return std::unexpected(ErrorCode::IoError);
    }

    if (st.st_size <= 0) {
        ::close(fd);
        return std::unexpected(ErrorCode::EmptyFile);
    }

    const std::size_t fileSize = static_cast<std::size_t>(st.st_size);
    // POSIX.1-2017 / GGUF-002: read-only private mapping avoids copying multi-GB weights.
    void* mapped = ::mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);

    if (mapped == MAP_FAILED)
        return std::unexpected(ErrorCode::IoError);

    return MappedFile(mapped, fileSize);
}

MappedFile::~MappedFile() noexcept
{
    if (m_data)
        ::munmap(m_data, m_size);
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : m_data(std::exchange(other.m_data, nullptr))
    , m_size(std::exchange(other.m_size, 0))
{
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept
{
    if (this != &other) {
        if (m_data)
            ::munmap(m_data, m_size);
        m_data = std::exchange(other.m_data, nullptr);
        m_size = std::exchange(other.m_size, 0);
    }
    return *this;
}

std::span<const std::byte> MappedFile::bytes() const noexcept
{
    if (!m_data)
        return { };
    return { static_cast<const std::byte*>(m_data), m_size };
}

} // namespace Gguf
