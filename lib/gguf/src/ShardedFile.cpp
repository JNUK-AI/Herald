// REQ-007, REQ-009, REQ-010, REQ-011, REQ-019 / GGUF-002, GGUF-005.
#include "gguf/ShardedFile.hpp"

#include <cstdio>
#include <string>

namespace Gguf {

namespace {

    /// @brief Builds the sibling shard path for a zero-based `shardIdx` matching `<prefix>-00001-of-MMMMM.gguf`.
    /// @param[in] firstPath Path to shard `0`.
    /// @param[in] shardIdx Zero-based shard index in `[0, shardCount)`.
    /// @param[in] shardCount Total shard count (`>= 2`).
    /// @return Formatted sibling shard path, or `std::nullopt` if `firstPath` does not match the GGUF split suffix.
    /// @throws std::bad_alloc if string construction fails.
    [[nodiscard]] std::optional<std::string> formatSiblingShardPath(
        std::string_view firstPath,
        std::uint32_t shardIdx,
        std::uint32_t shardCount)
    {
        char expectedSuffix[64];
        const int sufLen = std::snprintf(expectedSuffix, sizeof(expectedSuffix), "-00001-of-%05u.gguf", shardCount);
        if (sufLen <= 0 || static_cast<std::size_t>(sufLen) >= sizeof(expectedSuffix))
            return std::nullopt;
        const std::string_view expectedView(expectedSuffix, static_cast<std::size_t>(sufLen));
        if (firstPath.size() < expectedView.size()
            || firstPath.substr(firstPath.size() - expectedView.size()) != expectedView) {
            return std::nullopt;
        }
        const std::string_view prefix = firstPath.substr(0, firstPath.size() - expectedView.size());
        char newSuffix[64];
        const int newLen = std::snprintf(newSuffix, sizeof(newSuffix), "-%05u-of-%05u.gguf", shardIdx + 1U, shardCount);
        if (newLen <= 0 || static_cast<std::size_t>(newLen) >= sizeof(newSuffix))
            return std::nullopt;
        std::string out;
        out.reserve(prefix.size() + static_cast<std::size_t>(newLen));
        out.append(prefix);
        out.append(newSuffix, static_cast<std::size_t>(newLen));
        return out;
    }

    /// @brief Reads an optional `uint16_t` or `uint32_t` metadata integer as `uint32_t` (`GGUF-005`).
    /// @param[in] view Parsed GGUF file view.
    /// @param[in] key Metadata key name.
    /// @return Integer value if present with type `UInt16` or `UInt32`, otherwise `std::nullopt`.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::uint32_t> getSplitUInt(const FileView& view, std::string_view key) noexcept
    {
        const auto* entry = view.findMetadata(key);
        if (!entry)
            return std::nullopt;
        if (entry->type == MetadataType::UInt16) {
            if (const auto* val = std::get_if<std::uint16_t>(&entry->storage))
                return static_cast<std::uint32_t>(*val);
        }
        if (entry->type == MetadataType::UInt32) {
            if (const auto* val = std::get_if<std::uint32_t>(&entry->storage))
                return *val;
        }
        return std::nullopt;
    }

} // namespace

void ShardedModel::indexShard(std::size_t shardIndex)
{
    const FileView& view = *m_views[shardIndex];
    for (const TensorInfo& info : view.tensors()) {
        m_tensorIndex.insert_or_assign(
            std::string_view(info.name),
            TensorRef {
                .info = &info,
                .data = view.tensorData(info),
                .shardIndex = shardIndex });
    }
}

std::expected<ShardedModel, ErrorCode> ShardedModel::open(std::string_view firstShardPath)
{
    auto firstFile = MappedFile::openReadOnly(firstShardPath);
    if (!firstFile)
        return std::unexpected(firstFile.error());
    auto firstView = FileView::parse(firstFile->bytes());
    if (!firstView)
        return std::unexpected(firstView.error());

    const std::uint32_t splitCount = getSplitUInt(*firstView, "split.count").value_or(1U);
    const std::uint32_t firstNo = getSplitUInt(*firstView, "split.no").value_or(0U);
    if (splitCount == 0U || (splitCount > 1U && firstNo != 0U))
        return std::unexpected(ErrorCode::InvalidShardSequence);

    const std::optional<std::uint32_t> expectedTotalTensors = getSplitUInt(*firstView, "split.tensors.count");

    ShardedModel model;
    model.m_files.reserve(splitCount);
    model.m_views.reserve(splitCount);
    model.m_files.push_back(std::make_unique<MappedFile>(std::move(*firstFile)));
    model.m_views.push_back(std::make_unique<FileView>(std::move(*firstView)));
    model.indexShard(0);

    for (std::uint32_t i = 1; i < splitCount; ++i) {
        const auto siblingPath = formatSiblingShardPath(firstShardPath, i, splitCount);
        if (!siblingPath)
            return std::unexpected(ErrorCode::InvalidShardSequence);
        auto file = MappedFile::openReadOnly(*siblingPath);
        if (!file)
            return std::unexpected(file.error());
        auto view = FileView::parse(file->bytes());
        if (!view)
            return std::unexpected(view.error());

        const auto shardNo = getSplitUInt(*view, "split.no");
        const auto shardCnt = getSplitUInt(*view, "split.count");
        if (!shardNo || !shardCnt || *shardNo != i || *shardCnt != splitCount)
            return std::unexpected(ErrorCode::InvalidShardSequence);

        model.m_files.push_back(std::make_unique<MappedFile>(std::move(*file)));
        model.m_views.push_back(std::make_unique<FileView>(std::move(*view)));
        model.indexShard(i);
    }

    if (expectedTotalTensors && model.m_tensorIndex.size() != static_cast<std::size_t>(*expectedTotalTensors))
        return std::unexpected(ErrorCode::InvalidShardSequence);

    return model;
}

std::expected<ShardedModel, ErrorCode> ShardedModel::fromSingleBuffer(std::span<const std::byte> buffer)
{
    auto view = FileView::parse(buffer);
    if (!view)
        return std::unexpected(view.error());

    ShardedModel model;
    model.m_views.push_back(std::make_unique<FileView>(std::move(*view)));
    model.indexShard(0);
    return model;
}

std::optional<TensorRef> ShardedModel::findTensor(std::string_view name) const noexcept
{
    const auto it = m_tensorIndex.find(name);
    if (it == m_tensorIndex.end())
        return std::nullopt;
    return it->second;
}

} // namespace Gguf
