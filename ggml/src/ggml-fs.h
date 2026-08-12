#pragma once

// Minimal filesystem implementation for compatibility with older compilers.

#include <string>
#include <vector>
#include <memory>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <system_error>
#include <sys/stat.h>

#ifdef _WIN32
#   define WIN32_LEAN_AND_MEAN
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   include <windows.h>
#   define GGML_FS_SEP '\\'
#   define GGML_FS_SEP_STR "\\"
#else
#   include <dirent.h>
#   include <unistd.h>
#   define GGML_FS_SEP '/'
#   define GGML_FS_SEP_STR "/"
#endif

namespace ggml_fs {

// Minimal path class
class path {
public:
    path() = default;
    path(const char * s) : path_(s ? s : "") { normalize(); }
    path(const std::string & s) : path_(s) { normalize(); }
    path(const path &) = default;
    path(path &&) = default;
    path & operator=(const path &) = default;
    path & operator=(path &&) = default;

    static path u8path(const std::string & s) { return path(s); }
    static path u8path(const char * s) { return path(s); }

    const std::string & native() const { return path_; }
    const char * c_str() const { return path_.c_str(); }
    std::string string() const { return path_; }
    std::string u8string() const { return path_; }
    std::string generic_string() const {
        std::string s = path_;
#ifdef _WIN32
        for (char & c : s) { if (c == '\\') c = '/'; }
#endif
        return s;
    }
    std::string generic_u8string() const { return generic_string(); }

    operator std::string() const { return path_; }

    bool empty() const { return path_.empty(); }

    bool is_absolute() const {
#ifdef _WIN32
        return path_.size() >= 2 && path_[1] == ':';
#else
        return !path_.empty() && path_[0] == '/';
#endif
    }

    bool is_relative() const { return !is_absolute(); }

    path filename() const {
        if (path_.empty()) return path();
        size_t pos = path_.find_last_of("/\\");
        if (pos == std::string::npos) return *this;
        return path(path_.substr(pos + 1));
    }

    path extension() const {
        std::string fn = filename().string();
        size_t pos = fn.rfind('.');
        if (pos == std::string::npos || pos == 0) return path();
        return path(fn.substr(pos));
    }

    bool has_root_directory() const {
#ifdef _WIN32
        return path_.size() >= 2 && path_[1] == ':';
#else
        return !path_.empty() && path_[0] == '/';
#endif
    }

    path root_path() const {
#ifdef _WIN32
        if (path_.size() >= 2 && path_[1] == ':') {
            return path(path_.substr(0, 2) + GGML_FS_SEP_STR);
        }
#endif
        return path(is_absolute() ? GGML_FS_SEP_STR : "");
    }

    bool has_filename() const { return !filename().empty(); }

    bool has_parent_path() const { return !parent_path().empty(); }

    path stem() const {
        std::string fn = filename().string();
        size_t pos = fn.rfind('.');
        if (pos == std::string::npos || pos == 0) return path(fn);
        return path(fn.substr(0, pos));
    }

    path parent_path() const {
        if (path_.empty()) return path();
        size_t pos = path_.find_last_of("/\\");
        if (pos == std::string::npos) return path();
        if (pos == 0) return path("/");
        return path(path_.substr(0, pos));
    }

    static constexpr char preferred_separator = GGML_FS_SEP;

    path operator/(const path & other) const {
        if (path_.empty()) return other;
        if (other.path_.empty()) return *this;
        std::string result = path_;
        if (result.back() != '/' && result.back() != '\\') {
            result += GGML_FS_SEP;
        }
        result += other.path_;
        return path(result);
    }

    path & operator/=(const path & other) {
        *this = *this / other;
        return *this;
    }

    bool operator==(const path & other) const { return path_ == other.path_; }
    bool operator!=(const path & other) const { return path_ != other.path_; }
    bool operator<(const path & other) const { return path_ < other.path_; }

    int compare(const path & other) const { return path_.compare(other.path_); }

    // Split path into components
    std::vector<std::string> components() const {
        std::vector<std::string> parts;
        if (path_.empty()) return parts;
        size_t start = 0;
#ifndef _WIN32
        if (path_[0] == '/') {
            parts.push_back("/");
            start = 1;
        }
#else
        if (path_.size() >= 2 && path_[1] == ':') {
            parts.push_back(path_.substr(0, 2));
            start = 2;
            if (start < path_.size() && (path_[start] == '/' || path_[start] == '\\')) {
                start++;
            }
        }
#endif
        size_t pos;
        while ((pos = path_.find_first_of("/\\", start)) != std::string::npos) {
            if (pos > start) parts.push_back(path_.substr(start, pos - start));
            start = pos + 1;
        }
        if (start < path_.size()) parts.push_back(path_.substr(start));
        return parts;
    }

    // Path component iterator (returns path by value to avoid incomplete-type issues)
    class iterator {
    public:
        using value_type        = path;
        using reference         = path;  // return by value
        using pointer           = const path *;
        using difference_type   = std::ptrdiff_t;
        using iterator_category = std::input_iterator_tag;

        iterator() : idx_(0) {}
        iterator(std::vector<std::string> parts, size_t idx)
            : parts_(std::move(parts)), idx_(idx) {}

        path operator*() const {
            if (idx_ < parts_.size()) return path(parts_[idx_]);
            return path();
        }

        iterator & operator++() { ++idx_; return *this; }
        iterator   operator++(int) { iterator tmp = *this; ++idx_; return tmp; }

        bool operator==(const iterator & o) const {
            return idx_ == o.idx_ && parts_ == o.parts_;
        }
        bool operator!=(const iterator & o) const { return !(*this == o); }

    private:
        std::vector<std::string> parts_;
        size_t idx_;
    };

    iterator begin() const { auto p = components(); return iterator(p, 0); }
    iterator end()   const { auto p = components(); return iterator(p, p.size()); }

    // Normalize: resolve . and .. components
    path lexically_normal() const {
        if (path_.empty()) return path();
        auto parts = components();
        std::vector<std::string> result;
        bool is_abs = is_absolute();

        for (const auto & part : parts) {
            if (part == ".") {
                continue;
            } else if (part == "..") {
                if (!result.empty() && result.back() != "/" && result.back() != "..") {
                    result.pop_back();
                } else if (!is_abs) {
                    result.push_back("..");
                }
                // ignore ".." at root
            } else {
                result.push_back(part);
            }
        }

        if (result.empty()) return path(".");

        std::string out;
        for (size_t i = 0; i < result.size(); ++i) {
            if (i == 0) {
                out = result[i];
            } else {
                if (out.back() != '/') out += '/';
                out += result[i];
            }
        }
        return path(out);
    }

    // Compute lexically relative path from base to this
    path lexically_relative(const path & base) const {
        auto this_parts = lexically_normal().components();
        auto base_parts = base.lexically_normal().components();

        size_t common = 0;
        while (common < this_parts.size() && common < base_parts.size() &&
               this_parts[common] == base_parts[common]) {
            ++common;
        }

        std::vector<std::string> rel;
        for (size_t i = common; i < base_parts.size(); ++i) rel.push_back("..");
        for (size_t i = common; i < this_parts.size(); ++i) rel.push_back(this_parts[i]);

        if (rel.empty()) return path(".");

        std::string out;
        for (size_t i = 0; i < rel.size(); ++i) {
            if (i > 0) out += '/';
            out += rel[i];
        }
        return path(out);
    }

private:
    std::string path_;

    void normalize() {
#ifndef _WIN32
        for (char & c : path_) {
            if (c == '\\') c = '/';
        }
#endif
        while (path_.size() > 1 && (path_.back() == '/' || path_.back() == '\\')) {
            path_.pop_back();
        }
    }
};

inline path u8path(const std::string & s) { return path::u8path(s); }
inline path u8path(const char * s) { return path::u8path(s); }

// Get current working directory (declared before absolute() which uses it)
inline path current_path() {
#ifdef _WIN32
    char buf[MAX_PATH];
    if (GetCurrentDirectoryA(MAX_PATH, buf)) return path(buf);
#else
    char buf[4096];
    if (getcwd(buf, sizeof(buf))) return path(buf);
#endif
    return path(".");
}

inline path current_path(std::error_code & ec) {
    ec.clear();
#ifdef _WIN32
    char buf[MAX_PATH];
    if (GetCurrentDirectoryA(MAX_PATH, buf)) return path(buf);
#else
    char buf[4096];
    if (getcwd(buf, sizeof(buf))) return path(buf);
#endif
    ec = std::error_code(errno, std::generic_category());
    return path();
}

// Get absolute path
inline path absolute(const path & p) {
    if (p.is_absolute()) return p;
    return current_path() / p;
}

// Check if path exists
inline bool exists(const path & p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

inline bool exists(const path & p, std::error_code & ec) {
    struct stat st;
    if (stat(p.c_str(), &st) == 0) { ec.clear(); return true; }
    ec = std::error_code(errno, std::generic_category());
    return false;
}

// File status
struct file_status {
    bool exists_      = false;
    bool is_regular_  = false;
    bool is_directory_= false;
    bool is_symlink_  = false;
};

inline file_status status(const path & p) {
    file_status st;
    struct stat buf;
    if (stat(p.c_str(), &buf) == 0) {
        st.exists_      = true;
        st.is_regular_  = S_ISREG(buf.st_mode);
        st.is_directory_= S_ISDIR(buf.st_mode);
    }
    return st;
}

inline file_status status(const path & p, std::error_code & ec) {
    file_status st;
    struct stat buf;
    if (stat(p.c_str(), &buf) == 0) {
        st.exists_      = true;
        st.is_regular_  = S_ISREG(buf.st_mode);
        st.is_directory_= S_ISDIR(buf.st_mode);
        ec.clear();
    } else {
        ec = std::error_code(errno, std::generic_category());
    }
    return st;
}

inline file_status symlink_status(const path & p) {
    file_status st;
#ifndef _WIN32
    struct stat lbuf;
    if (lstat(p.c_str(), &lbuf) == 0) {
        st.exists_     = true;
        st.is_symlink_ = S_ISLNK(lbuf.st_mode);
        if (!st.is_symlink_) {
            st.is_regular_  = S_ISREG(lbuf.st_mode);
            st.is_directory_= S_ISDIR(lbuf.st_mode);
        } else {
            struct stat buf;
            if (stat(p.c_str(), &buf) == 0) {
                st.is_regular_  = S_ISREG(buf.st_mode);
                st.is_directory_= S_ISDIR(buf.st_mode);
            }
        }
    }
#else
    st = status(p);
#endif
    return st;
}

inline bool is_regular_file(const file_status & s) { return s.is_regular_; }
inline bool is_directory   (const file_status & s) { return s.is_directory_; }
inline bool is_symlink     (const file_status & s) { return s.is_symlink_; }

inline bool is_regular_file(const path & p) { return is_regular_file(status(p)); }
inline bool is_directory   (const path & p) { return is_directory(status(p)); }
inline bool is_symlink     (const path & p) { return is_symlink(symlink_status(p)); }

inline bool is_regular_file(const path & p, std::error_code & ec) {
    return is_regular_file(status(p, ec));
}
inline bool is_directory(const path & p, std::error_code & ec) {
    return is_directory(status(p, ec));
}
inline bool is_symlink(const path & p, std::error_code & ec) {
    ec.clear();
    return is_symlink(symlink_status(p));
}

// Get file size
inline std::uintmax_t file_size(const path & p) {
    struct stat buf;
    if (stat(p.c_str(), &buf) != 0) return static_cast<std::uintmax_t>(-1);
    return static_cast<std::uintmax_t>(buf.st_size);
}

inline std::uintmax_t file_size(const path & p, std::error_code & ec) {
    ec.clear();
    struct stat buf;
    if (stat(p.c_str(), &buf) != 0) {
        ec = std::error_code(errno, std::generic_category());
        return static_cast<std::uintmax_t>(-1);
    }
    return static_cast<std::uintmax_t>(buf.st_size);
}

// Remove file
inline bool remove(const path & p) {
    return ::remove(p.c_str()) == 0;
}

inline bool remove(const path & p, std::error_code & ec) {
    ec.clear();
    if (::remove(p.c_str()) != 0) {
        ec = std::error_code(errno, std::generic_category());
        return false;
    }
    return true;
}

// Rename / move file
inline void rename(const path & old_p, const path & new_p, std::error_code & ec) {
    ec.clear();
    if (::rename(old_p.c_str(), new_p.c_str()) != 0) {
        ec = std::error_code(errno, std::generic_category());
    }
}

// Create directories (mkdir -p)
inline bool create_directories(const path & p) {
    if (p.empty()) return false;
    // Collect path prefixes and create them
    const std::string & s = p.string();
    for (size_t i = 1; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == '/' || s[i] == '\\') {
            std::string sub = s.substr(0, i);
            struct stat st;
            if (stat(sub.c_str(), &st) == 0) {
                if (!S_ISDIR(st.st_mode)) return false;
                continue;
            }
#ifdef _WIN32
            if (_mkdir(sub.c_str()) != 0 && errno != EEXIST) return false;
#else
            if (::mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST) return false;
#endif
        }
    }
    return true;
}

inline bool create_directories(const path & p, std::error_code & ec) {
    ec.clear();
    if (!create_directories(p)) {
        ec = std::error_code(errno, std::generic_category());
        return false;
    }
    return true;
}

// Compute relative path from base to p
inline path relative(const path & p, const path & base, std::error_code & ec) {
    ec.clear();
    try {
        return absolute(p).lexically_normal().lexically_relative(
               absolute(base).lexically_normal());
    } catch (...) {
        ec = std::error_code(EINVAL, std::generic_category());
        return path();
    }
}

// Create symlink
inline void create_symlink(const path & target, const path & link, std::error_code & ec) {
    ec.clear();
#ifndef _WIN32
    if (::symlink(target.c_str(), link.c_str()) != 0) {
        ec = std::error_code(errno, std::generic_category());
    }
#else
    ec = std::error_code(ENOSYS, std::generic_category());
#endif
}

inline path read_symlink(const path & p, std::error_code & ec) {
    ec.clear();
#ifndef _WIN32
    std::vector<char> buf(PATH_MAX);
    ssize_t len = ::readlink(p.c_str(), buf.data(), buf.size() - 1);
    if (len < 0) {
        ec = std::error_code(errno, std::generic_category());
        return path();
    }
    buf[static_cast<size_t>(len)] = '\0';
    return path(std::string(buf.data(), static_cast<size_t>(len)));
#else
    ec = std::error_code(ENOSYS, std::generic_category());
    return path();
#endif
}

// Copy options
enum class copy_options { none = 0, overwrite_existing = 1, skip_existing = 2 };

// Copy file
inline bool copy_file(const path & from, const path & to, std::error_code & ec) {
    ec.clear();
    std::FILE * fin = std::fopen(from.c_str(), "rb");
    if (!fin) { ec = std::error_code(errno, std::generic_category()); return false; }
    std::FILE * fout = std::fopen(to.c_str(), "wb");
    if (!fout) {
        ec = std::error_code(errno, std::generic_category());
        std::fclose(fin);
        return false;
    }
    char buf[65536];
    size_t n;
    bool ok = true;
    while ((n = std::fread(buf, 1, sizeof(buf), fin)) > 0) {
        if (std::fwrite(buf, 1, n, fout) != n) {
            ec = std::error_code(errno, std::generic_category());
            ok = false;
            break;
        }
    }
    if (ok && std::ferror(fin)) {
        ec = std::error_code(errno, std::generic_category());
        ok = false;
    }
    std::fclose(fin);
    std::fclose(fout);
    return ok;
}

inline void copy(const path & from, const path & to, std::error_code & ec) {
    copy_file(from, to, ec);
}

// Get canonical (absolute, resolved) path
inline path canonical(const path & p) {
#ifdef _WIN32
    char buf[MAX_PATH];
    if (GetFullPathNameA(p.c_str(), MAX_PATH, buf, nullptr)) return path(buf);
    return p;
#else
    char buf[PATH_MAX];
    if (realpath(p.c_str(), buf)) return path(buf);
    return p;
#endif
}

// Get temporary directory
inline path temp_directory_path() {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD len = GetTempPathA(MAX_PATH, buf);
    if (len > 0) return path(std::string(buf, len));
    return path("C:\\Temp");
#else
    const char * tmp = std::getenv("TMPDIR");
    if (tmp && *tmp) return path(tmp);
    return path("/tmp");
#endif
}

inline path temp_directory_path(std::error_code & ec) {
    ec.clear();
    return temp_directory_path();
}

// Filesystem error exception class
class filesystem_error : public std::system_error {
public:
    filesystem_error(const std::string & what_arg, std::error_code ec)
        : std::system_error(ec, what_arg) {}
    filesystem_error(const std::string & what_arg, const path & p1, std::error_code ec)
        : std::system_error(ec, what_arg), path1_(p1) {}
    const path & path1() const noexcept { return path1_; }
private:
    path path1_;
};

// Directory iteration options
enum class directory_options { none = 0, skip_permission_denied = 1 };

// Directory entry
class directory_entry {
public:
    directory_entry() = default;
    explicit directory_entry(const ggml_fs::path & p) : path_(p) { refresh(); }

    void refresh() {
        is_regular_ = is_directory_ = is_symlink_ = false;
#ifndef _WIN32
        struct stat lbuf;
        if (lstat(path_.c_str(), &lbuf) == 0) {
            is_symlink_ = S_ISLNK(lbuf.st_mode);
            if (!is_symlink_) {
                is_regular_  = S_ISREG(lbuf.st_mode);
                is_directory_= S_ISDIR(lbuf.st_mode);
            } else {
                struct stat buf;
                if (stat(path_.c_str(), &buf) == 0) {
                    is_regular_  = S_ISREG(buf.st_mode);
                    is_directory_= S_ISDIR(buf.st_mode);
                }
            }
        }
#else
        struct stat buf;
        if (stat(path_.c_str(), &buf) == 0) {
            is_regular_  = S_ISREG(buf.st_mode);
            is_directory_= S_ISDIR(buf.st_mode);
        }
#endif
    }

    const ggml_fs::path & path() const { return path_; }

    bool exists()           const { return is_regular_ || is_directory_ || is_symlink_; }
    bool exists(std::error_code & ec)           const { ec.clear(); return exists(); }
    bool is_regular_file()  const { return is_regular_; }
    bool is_regular_file(std::error_code & ec)  const { ec.clear(); return is_regular_; }
    bool is_directory()     const { return is_directory_; }
    bool is_directory(std::error_code & ec)     const { ec.clear(); return is_directory_; }
    bool is_symlink()       const { return is_symlink_; }
    bool is_symlink(std::error_code & ec)       const { ec.clear(); return is_symlink_; }

    operator const ggml_fs::path &() const { return path_; }

private:
    ggml_fs::path path_;
    bool is_regular_  = false;
    bool is_directory_= false;
    bool is_symlink_  = false;
};

// Directory iterator
class directory_iterator {
public:
    using value_type        = directory_entry;
    using reference         = const directory_entry &;
    using pointer           = const directory_entry *;
    using difference_type   = std::ptrdiff_t;
    using iterator_category = std::input_iterator_tag;

    directory_iterator() : state_(nullptr) {}

    directory_iterator(const path & p, std::error_code & ec,
                       directory_options /*opts*/ = directory_options::none)
        : directory_iterator(p) {
        if (!state_) ec = std::error_code(errno, std::generic_category());
    }

    directory_iterator(const path & p, directory_options opts, std::error_code & ec)
        : directory_iterator(p, ec, opts) {}

    explicit directory_iterator(const path & p,
                                directory_options /*opts*/ = directory_options::none)
        : state_(std::make_shared<state>()) {
        state_->base_path = p;
#ifdef _WIN32
        std::string search = p.string() + "\\*";
        state_->dir_handle = FindFirstFileA(search.c_str(), &state_->find_data);
        if (state_->dir_handle == INVALID_HANDLE_VALUE) { state_.reset(); return; }
        advance_to_valid();
#else
        state_->dir = opendir(p.c_str());
        if (!state_->dir) { state_.reset(); return; }
        advance();
#endif
    }

    directory_iterator(const directory_iterator &) = default;
    directory_iterator & operator=(const directory_iterator &) = default;
    directory_iterator(directory_iterator &&) = default;
    directory_iterator & operator=(directory_iterator &&) = default;

    reference operator*()  const { return state_->current; }
    pointer   operator->() const { return &state_->current; }

    directory_iterator & operator++() { advance(); return *this; }
    directory_iterator   operator++(int) { directory_iterator t = *this; advance(); return t; }
    directory_iterator & increment(std::error_code & ec) {
        ec.clear();
        advance();
        return *this;
    }

    bool operator==(const directory_iterator & o) const {
        if (!state_ && !o.state_) return true;
        if (!state_ || !o.state_) return false;
        return state_->current.path() == o.state_->current.path();
    }
    bool operator!=(const directory_iterator & o) const { return !(*this == o); }

private:
    struct state {
        path base_path;
        directory_entry current;
#ifdef _WIN32
        HANDLE dir_handle = INVALID_HANDLE_VALUE;
        WIN32_FIND_DATAA find_data;
        ~state() { if (dir_handle != INVALID_HANDLE_VALUE) FindClose(dir_handle); }
#else
        DIR * dir = nullptr;
        ~state() { if (dir) closedir(dir); }
#endif
    };
    std::shared_ptr<state> state_;

    void advance() {
        if (!state_) return;
#ifdef _WIN32
        if (!FindNextFileA(state_->dir_handle, &state_->find_data)) { state_.reset(); return; }
        advance_to_valid();
#else
        advance_posix();
#endif
    }

#ifdef _WIN32
    void advance_to_valid() {
        while (state_) {
            if (strcmp(state_->find_data.cFileName, ".") != 0 &&
                strcmp(state_->find_data.cFileName, "..") != 0) {
                state_->current = directory_entry(state_->base_path / path(state_->find_data.cFileName));
                return;
            }
            if (!FindNextFileA(state_->dir_handle, &state_->find_data)) { state_.reset(); return; }
        }
    }
#else
    void advance_posix() {
        struct dirent * entry;
        while ((entry = readdir(state_->dir)) != nullptr) {
            if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;
            state_->current = directory_entry(state_->base_path / path(entry->d_name));
            return;
        }
        state_.reset();
    }
#endif
};

inline directory_iterator begin(directory_iterator iter) noexcept { return iter; }
inline directory_iterator end(const directory_iterator &)  noexcept { return directory_iterator(); }

// Recursive directory iterator (collects all entries eagerly)
class recursive_directory_iterator {
public:
    using value_type        = directory_entry;
    using reference         = const directory_entry &;
    using pointer           = const directory_entry *;
    using difference_type   = std::ptrdiff_t;
    using iterator_category = std::input_iterator_tag;

    recursive_directory_iterator() : idx_(SIZE_MAX) {}

    explicit recursive_directory_iterator(const path & p,
                                          directory_options /*opts*/ = directory_options::none)
        : idx_(0) {
        collect(p);
        if (entries_.empty()) idx_ = SIZE_MAX;
    }

    recursive_directory_iterator(const path & p, directory_options opts, std::error_code & ec)
        : recursive_directory_iterator(p, opts) {
        ec.clear();
    }

    recursive_directory_iterator(const recursive_directory_iterator &) = default;
    recursive_directory_iterator & operator=(const recursive_directory_iterator &) = default;

    reference operator*()  const { return entries_[idx_]; }
    pointer   operator->() const { return &entries_[idx_]; }

    recursive_directory_iterator & operator++() {
        ++idx_;
        if (idx_ >= entries_.size()) idx_ = SIZE_MAX;
        return *this;
    }

    recursive_directory_iterator operator++(int) {
        recursive_directory_iterator t = *this;
        ++(*this);
        return t;
    }

    bool operator==(const recursive_directory_iterator & o) const { return idx_ == o.idx_; }
    bool operator!=(const recursive_directory_iterator & o) const { return idx_ != o.idx_; }

private:
    std::vector<directory_entry> entries_;
    size_t idx_;

    void collect(const path & p) {
        directory_iterator it(p);
        directory_iterator end_it;
        for (; it != end_it; ++it) {
            entries_.push_back(*it);
            if (it->is_directory() && !it->is_symlink()) {
                collect(it->path());
            }
        }
    }
};

inline recursive_directory_iterator begin(recursive_directory_iterator iter) noexcept { return iter; }
inline recursive_directory_iterator end(const recursive_directory_iterator &)  noexcept {
    return recursive_directory_iterator();
}

} // namespace ggml_fs
