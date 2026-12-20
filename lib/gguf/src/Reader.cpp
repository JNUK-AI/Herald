// REQ-007, REQ-009, REQ-010, REQ-011 / GGUF-001, GGUF-002.
#include "gguf/Reader.hpp"

#include <cstring>
#include <limits>
#include <utility>

namespace Gguf {

namespace {

    /// @brief Checks whether `value` is a non-zero power of two (`GGUF v3` alignment rule).
    /// @param[in] value Candidate alignment value.
    /// @return `true` if `value` is a positive power of two.
    /// @throws None (noexcept).
    [[nodiscard]] bool isPowerOfTwo(std::uint64_t value) noexcept
    {
        return value != 0 && (value & (value - 1)) == 0;
    }

    /// @brief Overflow-checked addition of two unsigned 64-bit integers.
    /// @param[in] lhs First addend.
    /// @param[in] rhs Second addend.
    /// @return Sum on success, or `ErrorCode::ArithmeticOverflow`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<std::uint64_t, ErrorCode> checkedAdd(std::uint64_t lhs, std::uint64_t rhs) noexcept
    {
        if (lhs > std::numeric_limits<std::uint64_t>::max() - rhs)
            return std::unexpected(ErrorCode::ArithmeticOverflow);
        return lhs + rhs;
    }

    /// @brief Overflow-checked multiplication of two unsigned 64-bit integers.
    /// @param[in] lhs First factor.
    /// @param[in] rhs Second factor.
    /// @return Product on success, or `ErrorCode::ArithmeticOverflow`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<std::uint64_t, ErrorCode> checkedMul(std::uint64_t lhs, std::uint64_t rhs) noexcept
    {
        if (lhs != 0 && rhs > std::numeric_limits<std::uint64_t>::max() / lhs)
            return std::unexpected(ErrorCode::ArithmeticOverflow);
        return lhs * rhs;
    }

    /// @brief Converts a raw `uint32_t` tag into a validated `TensorType`.
    /// @param[in] raw Raw little-endian tensor type code from GGUF header.
    /// @return Validated `TensorType`, or `std::nullopt` if unknown.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<TensorType> toTensorType(std::uint32_t raw) noexcept
    {
        switch (raw) {
        case 0:
            return TensorType::F32;
        case 1:
            return TensorType::F16;
        case 2:
            return TensorType::Q4_0;
        case 3:
            return TensorType::Q4_1;
        case 6:
            return TensorType::Q5_0;
        case 7:
            return TensorType::Q5_1;
        case 8:
            return TensorType::Q8_0;
        case 9:
            return TensorType::Q8_1;
        case 10:
            return TensorType::Q2_K;
        case 11:
            return TensorType::Q3_K;
        case 12:
            return TensorType::Q4_K;
        case 13:
            return TensorType::Q5_K;
        case 14:
            return TensorType::Q6_K;
        case 15:
            return TensorType::Q8_K;
        case 20:
            return TensorType::IQ4_NL;
        case 23:
            return TensorType::IQ4_XS;
        case 30:
            return TensorType::BF16;
        default:
            return std::nullopt;
        }
    }

    /// @brief Bounds-checked little-endian binary cursor over a GGUF byte span (`GGUF-001`, `GGUF-002`).
    /// @details Uses `std::memcpy` for every scalar read to avoid strict-aliasing or alignment UB.
    class Cursor {
    public:
        /// @brief Constructs a cursor positioned at offset `0` of `buffer`.
        /// @param[in] buffer Read-only GGUF file buffer.
        /// @throws None (noexcept).
        explicit Cursor(std::span<const std::byte> buffer) noexcept
            : m_buffer(buffer)
        {
        }

        /// @brief Returns the current byte offset within the buffer.
        /// @return Current read offset.
        /// @throws None (noexcept).
        [[nodiscard]] std::size_t position() const noexcept { return m_pos; }

        /// @brief Reads a fixed-size trivially copyable scalar value via `std::memcpy`.
        /// @tparam T Trivially copyable scalar type.
        /// @return Decoded value, or `ErrorCode::UnexpectedEof`.
        /// @throws None (noexcept).
        template <typename T>
        [[nodiscard]] std::expected<T, ErrorCode> readScalar() noexcept
        {
            if (m_pos > m_buffer.size() || m_buffer.size() - m_pos < sizeof(T))
                return std::unexpected(ErrorCode::UnexpectedEof);
            T value { };
            std::memcpy(&value, m_buffer.data() + m_pos, sizeof(T));
            m_pos += sizeof(T);
            return value;
        }

        /// @brief Reads a GGUF length-prefixed UTF-8 string (`uint64_t len` + bytes).
        /// @return Decoded string, or `ErrorCode::UnexpectedEof` / `ArithmeticOverflow`.
        /// @throws std::bad_alloc if string allocation fails.
        [[nodiscard]] std::expected<std::string, ErrorCode> readString()
        {
            const auto len = readScalar<std::uint64_t>();
            if (!len)
                return std::unexpected(len.error());
            if (*len > m_buffer.size() - m_pos)
                return std::unexpected(ErrorCode::UnexpectedEof);
            std::string result(reinterpret_cast<const char*>(m_buffer.data() + m_pos), static_cast<std::size_t>(*len));
            m_pos += static_cast<std::size_t>(*len);
            return result;
        }

        /// @brief Reads a typed homogeneous metadata array element sequence.
        /// @tparam T Element scalar type.
        /// @param[in] count Number of elements to read.
        /// @return Vector of decoded elements, or `ErrorCode::UnexpectedEof`.
        /// @throws std::bad_alloc if vector allocation fails.
        template <typename T>
        [[nodiscard]] std::expected<std::vector<T>, ErrorCode> readScalarArray(std::uint64_t count)
        {
            const auto bytesNeeded = checkedMul(count, sizeof(T));
            if (!bytesNeeded)
                return std::unexpected(bytesNeeded.error());
            if (*bytesNeeded > m_buffer.size() - m_pos)
                return std::unexpected(ErrorCode::UnexpectedEof);

            std::vector<T> items;
            items.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                T val { };
                std::memcpy(&val, m_buffer.data() + m_pos, sizeof(T));
                m_pos += sizeof(T);
                items.push_back(val);
            }
            return items;
        }

        /// @brief Reads a GGUF metadata value matching `type`.
        /// @param[in] type Declared metadata type tag.
        /// @return Parsed `MetadataValue`, or `ErrorCode`.
        /// @throws std::bad_alloc if string/array allocation fails.
        [[nodiscard]] std::expected<MetadataValue, ErrorCode> readMetadataValue(MetadataType type)
        {
            MetadataValue out;
            out.type = type;

            switch (type) {
            case MetadataType::UInt8: {
                auto v = readScalar<std::uint8_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Int8: {
                auto v = readScalar<std::int8_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::UInt16: {
                auto v = readScalar<std::uint16_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Int16: {
                auto v = readScalar<std::int16_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::UInt32: {
                auto v = readScalar<std::uint32_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Int32: {
                auto v = readScalar<std::int32_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Float32: {
                auto v = readScalar<float>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Bool: {
                auto v = readScalar<std::uint8_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = (*v != 0);
                return out;
            }
            case MetadataType::String: {
                auto v = readString();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = std::move(*v);
                return out;
            }
            case MetadataType::UInt64: {
                auto v = readScalar<std::uint64_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Int64: {
                auto v = readScalar<std::int64_t>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Float64: {
                auto v = readScalar<double>();
                if (!v)
                    return std::unexpected(v.error());
                out.storage = *v;
                return out;
            }
            case MetadataType::Array: {
                const auto rawElemType = readScalar<std::uint32_t>();
                if (!rawElemType)
                    return std::unexpected(rawElemType.error());
                const auto count = readScalar<std::uint64_t>();
                if (!count)
                    return std::unexpected(count.error());
                if (*rawElemType > static_cast<std::uint32_t>(MetadataType::Float64))
                    return std::unexpected(ErrorCode::InvalidMetadataType);
                const auto elemType = static_cast<MetadataType>(*rawElemType);
                switch (elemType) {
                case MetadataType::UInt8: {
                    auto a = readScalarArray<std::uint8_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Int8: {
                    auto a = readScalarArray<std::int8_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::UInt16: {
                    auto a = readScalarArray<std::uint16_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Int16: {
                    auto a = readScalarArray<std::int16_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::UInt32: {
                    auto a = readScalarArray<std::uint32_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Int32: {
                    auto a = readScalarArray<std::int32_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Float32: {
                    auto a = readScalarArray<float>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Bool: {
                    auto raw = readScalarArray<std::uint8_t>(*count);
                    if (!raw)
                        return std::unexpected(raw.error());
                    std::vector<bool> bools;
                    bools.reserve(raw->size());
                    for (const std::uint8_t b : *raw)
                        bools.push_back(b != 0);
                    out.storage = std::move(bools);
                    return out;
                }
                case MetadataType::String: {
                    std::vector<std::string> strings;
                    strings.reserve(static_cast<std::size_t>(*count));
                    for (std::uint64_t i = 0; i < *count; ++i) {
                        auto s = readString();
                        if (!s)
                            return std::unexpected(s.error());
                        strings.push_back(std::move(*s));
                    }
                    out.storage = std::move(strings);
                    return out;
                }
                case MetadataType::UInt64: {
                    auto a = readScalarArray<std::uint64_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Int64: {
                    auto a = readScalarArray<std::int64_t>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Float64: {
                    auto a = readScalarArray<double>(*count);
                    if (!a)
                        return std::unexpected(a.error());
                    out.storage = std::move(*a);
                    return out;
                }
                case MetadataType::Array:
                    // Nested arrays are disallowed by GGUF v3 specification.
                    return std::unexpected(ErrorCode::InvalidMetadataType);
                }
            }
            }
            return std::unexpected(ErrorCode::InvalidMetadataType);
        }

    private:
        std::span<const std::byte> m_buffer; ///< Source GGUF byte span.
        std::size_t m_pos { 0 }; ///< Current byte offset.
    };

} // namespace

std::optional<std::uint64_t> tensorBlockElements(TensorType type) noexcept
{
    switch (type) {
    case TensorType::F32:
    case TensorType::F16:
    case TensorType::BF16:
        return 1;
    case TensorType::Q4_0:
    case TensorType::Q4_1:
    case TensorType::Q5_0:
    case TensorType::Q5_1:
    case TensorType::Q8_0:
    case TensorType::Q8_1:
    case TensorType::IQ4_NL:
        return 32;
    case TensorType::Q2_K:
    case TensorType::Q3_K:
    case TensorType::Q4_K:
    case TensorType::Q5_K:
    case TensorType::Q6_K:
    case TensorType::Q8_K:
    case TensorType::IQ4_XS:
        return superBlockElements;
    }
    return std::nullopt;
}

std::optional<std::uint64_t> tensorBlockBytes(TensorType type) noexcept
{
    switch (type) {
    case TensorType::F32:
        return 4;
    case TensorType::F16:
    case TensorType::BF16:
        return 2;
    case TensorType::Q4_0:
        return 18;
    case TensorType::Q4_1:
        return 20;
    case TensorType::Q5_0:
        return 22;
    case TensorType::Q5_1:
        return 24;
    case TensorType::Q8_0:
        return 34;
    case TensorType::Q8_1:
        return 36;
    case TensorType::Q2_K:
        return 84;
    case TensorType::Q3_K:
        return 110;
    case TensorType::Q4_K:
        return q4KBlockBytes;
    case TensorType::Q5_K:
        return 176;
    case TensorType::Q6_K:
        return q6KBlockBytes;
    case TensorType::Q8_K:
        return 292;
    case TensorType::IQ4_NL:
        return iq4NlBlockBytes;
    case TensorType::IQ4_XS:
        return iq4XsBlockBytes;
    }
    return std::nullopt;
}

std::expected<std::uint64_t, ErrorCode> computeTensorByteSize(
    TensorType type,
    std::span<const std::uint64_t> dimensions) noexcept
{
    if (dimensions.empty() || dimensions.size() > maxDimensions)
        return std::unexpected(ErrorCode::InvalidTensorDimensions);

    const auto blockElems = tensorBlockElements(type);
    const auto blockBytes = tensorBlockBytes(type);
    if (!blockElems || !blockBytes)
        return std::unexpected(ErrorCode::UnsupportedTensorType);

    std::uint64_t totalElems = 1;
    for (const std::uint64_t dim : dimensions) {
        if (dim == 0)
            return std::unexpected(ErrorCode::InvalidTensorDimensions);
        const auto prod = checkedMul(totalElems, dim);
        if (!prod)
            return std::unexpected(prod.error());
        totalElems = *prod;
    }

    if ((totalElems % *blockElems) != 0)
        return std::unexpected(ErrorCode::InvalidTensorDimensions);

    const std::uint64_t blocks = totalElems / *blockElems;
    return checkedMul(blocks, *blockBytes);
}

std::string_view describeError(ErrorCode code) noexcept
{
    // Exhaustive switch without default: (-Werror=switch enforces coverage, ISO/IEC 14882:2024).
    switch (code) {
    case ErrorCode::InvalidMagic:
        return "Invalid GGUF magic bytes (expected 'GGUF')";
    case ErrorCode::UnsupportedVersion:
        return "Unsupported GGUF format version (expected v3)";
    case ErrorCode::UnexpectedEof:
        return "Unexpected end of GGUF file";
    case ErrorCode::InvalidMetadataType:
        return "Invalid or unsupported GGUF metadata type";
    case ErrorCode::InvalidAlignment:
        return "Invalid GGUF tensor alignment (must be a power of two)";
    case ErrorCode::InvalidTensorDimensions:
        return "Invalid GGUF tensor dimensions";
    case ErrorCode::UnsupportedTensorType:
        return "Unsupported GGUF tensor quantization type";
    case ErrorCode::TensorOutOfBounds:
        return "GGUF tensor payload extends past end of file";
    case ErrorCode::ArithmeticOverflow:
        return "Arithmetic overflow while computing GGUF offsets or sizes";
    case ErrorCode::IoError:
        return "POSIX I/O error while mapping GGUF file";
    case ErrorCode::EmptyFile:
        return "GGUF file is empty";
    case ErrorCode::InvalidShardSequence:
        return "Invalid multi-shard GGUF split sequence or filename";
    }
    std::unreachable();
}

std::expected<FileView, ErrorCode> FileView::parse(std::span<const std::byte> buffer)
{
    if (buffer.size() < magicBytes.size())
        return std::unexpected(ErrorCode::UnexpectedEof);

    if (std::memcmp(buffer.data(), magicBytes.data(), magicBytes.size()) != 0)
        return std::unexpected(ErrorCode::InvalidMagic);

    Cursor cursor(buffer.subspan(magicBytes.size()));

    const auto version = cursor.readScalar<std::uint32_t>();
    if (!version)
        return std::unexpected(version.error());
    if (*version != supportedVersion)
        return std::unexpected(ErrorCode::UnsupportedVersion);

    const auto tensorCount = cursor.readScalar<std::uint64_t>();
    if (!tensorCount)
        return std::unexpected(tensorCount.error());

    const auto metadataCount = cursor.readScalar<std::uint64_t>();
    if (!metadataCount)
        return std::unexpected(metadataCount.error());

    FileView view;
    view.m_buffer = buffer;
    view.m_version = *version;
    view.m_metadata.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(*metadataCount, 4096)));

    for (std::uint64_t i = 0; i < *metadataCount; ++i) {
        auto key = cursor.readString();
        if (!key)
            return std::unexpected(key.error());

        const auto rawType = cursor.readScalar<std::uint32_t>();
        if (!rawType)
            return std::unexpected(rawType.error());
        if (*rawType > static_cast<std::uint32_t>(MetadataType::Float64))
            return std::unexpected(ErrorCode::InvalidMetadataType);

        auto value = cursor.readMetadataValue(static_cast<MetadataType>(*rawType));
        if (!value)
            return std::unexpected(value.error());

        view.m_metadata.emplace_back(std::move(*key), std::move(*value));
    }

    if (const auto alignOpt = view.getUInt32("general.alignment")) {
        if (!isPowerOfTwo(*alignOpt))
            return std::unexpected(ErrorCode::InvalidAlignment);
        view.m_alignment = static_cast<std::size_t>(*alignOpt);
    }

    view.m_tensors.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(*tensorCount, 4096)));
    for (std::uint64_t i = 0; i < *tensorCount; ++i) {
        auto name = cursor.readString();
        if (!name)
            return std::unexpected(name.error());

        const auto dimCount = cursor.readScalar<std::uint32_t>();
        if (!dimCount)
            return std::unexpected(dimCount.error());
        if (*dimCount == 0 || *dimCount > maxDimensions)
            return std::unexpected(ErrorCode::InvalidTensorDimensions);

        TensorInfo info;
        info.name = std::move(*name);
        info.dimensionCount = *dimCount;
        for (std::uint32_t d = 0; d < *dimCount; ++d) {
            const auto dim = cursor.readScalar<std::uint64_t>();
            if (!dim)
                return std::unexpected(dim.error());
            info.dimensions[d] = *dim;
        }

        const auto rawTensorType = cursor.readScalar<std::uint32_t>();
        if (!rawTensorType)
            return std::unexpected(rawTensorType.error());
        const auto tensorType = toTensorType(*rawTensorType);
        if (!tensorType)
            return std::unexpected(ErrorCode::UnsupportedTensorType);
        info.type = *tensorType;

        const auto offset = cursor.readScalar<std::uint64_t>();
        if (!offset)
            return std::unexpected(offset.error());
        info.offset = *offset;

        const auto byteSize = computeTensorByteSize(info.type, std::span(info.dimensions).first(info.dimensionCount));
        if (!byteSize)
            return std::unexpected(byteSize.error());
        info.byteSize = *byteSize;

        view.m_tensors.push_back(std::move(info));
    }

    // Align tensor data start offset relative to the beginning of the GGUF file (GGUF v3 spec).
    const std::uint64_t rawHeaderEnd = static_cast<std::uint64_t>(magicBytes.size() + cursor.position());
    const std::uint64_t alignMask = static_cast<std::uint64_t>(view.m_alignment - 1);
    const auto padded = checkedAdd(rawHeaderEnd, alignMask);
    if (!padded)
        return std::unexpected(padded.error());
    view.m_tensorDataOffset = *padded & ~alignMask;

    if (view.m_tensorDataOffset > buffer.size())
        return std::unexpected(ErrorCode::TensorOutOfBounds);

    // GGUF-002 / LoadedSoundnessInv: verify every tensor payload fits strictly within buffer.
    for (const auto& info : view.m_tensors) {
        const auto absStart = checkedAdd(view.m_tensorDataOffset, info.offset);
        if (!absStart)
            return std::unexpected(absStart.error());
        const auto absEnd = checkedAdd(*absStart, info.byteSize);
        if (!absEnd)
            return std::unexpected(absEnd.error());
        if (*absEnd > buffer.size())
            return std::unexpected(ErrorCode::TensorOutOfBounds);
    }

    return view;
}

const MetadataValue* FileView::findMetadata(std::string_view key) const noexcept
{
    for (const auto& [entryKey, entryVal] : m_metadata) {
        if (entryKey == key)
            return &entryVal;
    }
    return nullptr;
}

std::optional<std::string_view> FileView::getString(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::String)
        return std::nullopt;
    if (const auto* str = std::get_if<std::string>(&entry->storage))
        return *str;
    return std::nullopt;
}

std::optional<std::uint32_t> FileView::getUInt32(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::UInt32)
        return std::nullopt;
    if (const auto* val = std::get_if<std::uint32_t>(&entry->storage))
        return *val;
    return std::nullopt;
}

std::optional<std::uint64_t> FileView::getUInt64(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::UInt64)
        return std::nullopt;
    if (const auto* val = std::get_if<std::uint64_t>(&entry->storage))
        return *val;
    return std::nullopt;
}

std::optional<float> FileView::getFloat32(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::Float32)
        return std::nullopt;
    if (const auto* val = std::get_if<float>(&entry->storage))
        return *val;
    return std::nullopt;
}

std::optional<bool> FileView::getBool(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::Bool)
        return std::nullopt;
    if (const auto* val = std::get_if<bool>(&entry->storage))
        return *val;
    return std::nullopt;
}

const std::vector<bool>* FileView::getBoolArray(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::Array)
        return nullptr;
    return std::get_if<std::vector<bool>>(&entry->storage);
}

const std::vector<std::int32_t>* FileView::getInt32Array(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::Array)
        return nullptr;
    return std::get_if<std::vector<std::int32_t>>(&entry->storage);
}

const std::vector<std::uint32_t>* FileView::getUInt32Array(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::Array)
        return nullptr;
    return std::get_if<std::vector<std::uint32_t>>(&entry->storage);
}

const std::vector<std::uint64_t>* FileView::getUInt64Array(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::Array)
        return nullptr;
    return std::get_if<std::vector<std::uint64_t>>(&entry->storage);
}

const std::vector<std::int64_t>* FileView::getInt64Array(std::string_view key) const noexcept
{
    const auto* entry = findMetadata(key);
    if (!entry || entry->type != MetadataType::Array)
        return nullptr;
    return std::get_if<std::vector<std::int64_t>>(&entry->storage);
}

const TensorInfo* FileView::findTensor(std::string_view name) const noexcept
{
    for (const auto& info : m_tensors) {
        if (info.name == name)
            return &info;
    }
    return nullptr;
}

std::span<const std::byte> FileView::tensorData(const TensorInfo& info) const noexcept
{
    const std::size_t start = static_cast<std::size_t>(m_tensorDataOffset + info.offset);
    return m_buffer.subspan(start, static_cast<std::size_t>(info.byteSize));
}

} // namespace Gguf
