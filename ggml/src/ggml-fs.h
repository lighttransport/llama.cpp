#pragma once

// Minimal filesystem implementation for compatibility with older compilers (GCC < 9)
// that require explicit -lstdc++fs linking for std::filesystem

#include <string>
#include <vector>
#include <memory>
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
#   define PATH_SEP '\\'
#   define PATH_SEP_STR "\\"
#else
#   include <dirent.h>
#   include <unistd.h>
#   define PATH_SEP '/'
#   define PATH_SEP_STR "/"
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

    // Create path from UTF-8 string (same as constructor for our purposes)
    static path u8path(const std::string & s) { return path(s); }
    static path u8path(const char * s) { return path(s); }

    const std::string & native() const { return path_; }
    const char * c_str() const { return path_.c_str(); }
    std::string string() const { return path_; }
    std::string u8string() const { return path_; }

    // Implicit conversion to string for compatibility
    operator std::string() const { return path_; }

    bool empty() const { return path_.empty(); }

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

    bool has_filename() const {
        return !filename().empty();
    }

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

    static constexpr char preferred_separator = PATH_SEP;

    path operator/(const path & other) const {
        if (path_.empty()) return other;
        if (other.path_.empty()) return *this;
        std::string result = path_;
        if (result.back() != '/' && result.back() != '\\') {
            result += PATH_SEP;
        }
        result += other.path_;
        return path(result);
    }

    bool operator==(const path & other) const { return path_ == other.path_; }
    bool operator!=(const path & other) const { return path_ != other.path_; }

    int compare(const path & other) const { return path_.compare(other.path_); }

private:
    std::string path_;

    void normalize() {
        // Convert backslashes to forward slashes on non-Windows, or vice versa
#ifndef _WIN32
        for (char & c : path_) {
            if (c == '\\') c = '/';
        }
#endif
        // Remove trailing slash unless it's root
        while (path_.size() > 1 && (path_.back() == '/' || path_.back() == '\\')) {
            path_.pop_back();
        }
    }
};

inline path u8path(const std::string & s) { return path::u8path(s); }
inline path u8path(const char * s) { return path::u8path(s); }

// Check if path exists
inline bool exists(const path & p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

inline bool exists(const path & p, std::error_code & ec) {
    struct stat st;
    if (stat(p.c_str(), &st) == 0) {
        ec.clear();
        return true;
    }
    ec = std::error_code(errno, std::generic_category());
    return false;
}

// Get file status
struct file_status {
    bool exists_ = false;
    bool is_regular_ = false;
    bool is_directory_ = false;
};

inline file_status status(const path & p) {
    file_status st;
    struct stat buf;
    if (stat(p.c_str(), &buf) == 0) {
        st.exists_ = true;
        st.is_regular_ = S_ISREG(buf.st_mode);
        st.is_directory_ = S_ISDIR(buf.st_mode);
    }
    return st;
}

inline file_status status(const path & p, std::error_code & ec) {
    file_status st;
    struct stat buf;
    if (stat(p.c_str(), &buf) == 0) {
        st.exists_ = true;
        st.is_regular_ = S_ISREG(buf.st_mode);
        st.is_directory_ = S_ISDIR(buf.st_mode);
        ec.clear();
    } else {
        ec = std::error_code(errno, std::generic_category());
    }
    return st;
}

inline bool is_regular_file(const file_status & s) { return s.is_regular_; }
inline bool is_directory(const file_status & s) { return s.is_directory_; }

// Convenience overloads that take a path directly
inline bool is_regular_file(const path & p) { return is_regular_file(status(p)); }
inline bool is_directory(const path & p) { return is_directory(status(p)); }

// Get file size
inline std::uintmax_t file_size(const path & p) {
    struct stat buf;
    if (stat(p.c_str(), &buf) != 0) {
        return static_cast<std::uintmax_t>(-1);
    }
    return static_cast<std::uintmax_t>(buf.st_size);
}

// Remove file
inline bool remove(const path & p) {
    return ::remove(p.c_str()) == 0;
}

// Get canonical (absolute, resolved) path
inline path canonical(const path & p) {
#ifdef _WIN32
    char buf[MAX_PATH];
    if (GetFullPathNameA(p.c_str(), MAX_PATH, buf, nullptr)) {
        return path(buf);
    }
    return p;
#else
    char buf[PATH_MAX];
    if (realpath(p.c_str(), buf)) {
        return path(buf);
    }
    return p;
#endif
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

// Get current working directory
inline path current_path() {
#ifdef _WIN32
    char buf[MAX_PATH];
    if (GetCurrentDirectoryA(MAX_PATH, buf)) {
        return path(buf);
    }
#else
    char buf[4096];
    if (getcwd(buf, sizeof(buf))) {
        return path(buf);
    }
#endif
    return path(".");
}

// Directory iteration options
enum class directory_options {
    none = 0,
    skip_permission_denied = 1
};

// Directory entry
class directory_entry {
public:
    directory_entry() = default;
    directory_entry(const ggml_fs::path & p) : path_(p) {
        struct stat buf;
        if (stat(p.c_str(), &buf) == 0) {
            is_regular_ = S_ISREG(buf.st_mode);
            is_directory_ = S_ISDIR(buf.st_mode);
        }
    }

    const ggml_fs::path & path() const { return path_; }
    bool exists() const { return is_regular_ || is_directory_; }
    bool exists(std::error_code & ec) const { ec.clear(); return is_regular_ || is_directory_; }
    bool is_regular_file() const { return is_regular_; }
    bool is_regular_file(std::error_code & ec) const { ec.clear(); return is_regular_; }
    bool is_directory() const { return is_directory_; }
    bool is_directory(std::error_code & ec) const { ec.clear(); return is_directory_; }

    // Implicit conversion to path (like std::filesystem::directory_entry)
    operator const ggml_fs::path &() const { return path_; }

private:
    ggml_fs::path path_;
    bool is_regular_ = false;
    bool is_directory_ = false;
};

// Directory iterator - uses shared_ptr for copyability (like std::filesystem)
class directory_iterator {
public:
    using value_type = directory_entry;
    using reference = const directory_entry &;
    using pointer = const directory_entry *;
    using difference_type = std::ptrdiff_t;
    using iterator_category = std::input_iterator_tag;

    // End iterator / default constructor
    directory_iterator() : state_(nullptr) {}

    directory_iterator(const path & p, std::error_code & ec, directory_options /*opts*/ = directory_options::none)
        : directory_iterator(p) {
        if (!state_) {
            ec = std::error_code(errno, std::generic_category());
        }
    }

    directory_iterator(const path & p, directory_options /*opts*/ = directory_options::none)
        : state_(std::make_shared<state>()) {
        state_->base_path = p;
#ifdef _WIN32
        std::string search_path = p.string() + "\\*";
        state_->dir_handle = FindFirstFileA(search_path.c_str(), &state_->find_data);
        if (state_->dir_handle == INVALID_HANDLE_VALUE) {
            state_.reset();
        } else {
            advance_to_valid();
        }
#else
        state_->dir = opendir(p.c_str());
        if (!state_->dir) {
            state_.reset();
        } else {
            advance(); // advance to first entry
        }
#endif
    }

    // Copyable (shared state)
    directory_iterator(const directory_iterator &) = default;
    directory_iterator & operator=(const directory_iterator &) = default;

    // Movable
    directory_iterator(directory_iterator &&) = default;
    directory_iterator & operator=(directory_iterator &&) = default;

    reference operator*() const { return state_->current; }
    pointer operator->() const { return &state_->current; }

    directory_iterator & operator++() {
        advance();
        return *this;
    }

    directory_iterator operator++(int) {
        directory_iterator tmp = *this;
        advance();
        return tmp;
    }

    bool operator==(const directory_iterator & other) const {
        // Both end iterators
        if (!state_ && !other.state_) return true;
        // One is end, one is not
        if (!state_ || !other.state_) return false;
        // Both valid - compare by path (simplified)
        return state_->current.path() == other.state_->current.path();
    }

    bool operator!=(const directory_iterator & other) const {
        return !(*this == other);
    }

private:
    struct state {
        path base_path;
        directory_entry current;
#ifdef _WIN32
        HANDLE dir_handle = INVALID_HANDLE_VALUE;
        WIN32_FIND_DATAA find_data;

        ~state() {
            if (dir_handle != INVALID_HANDLE_VALUE) {
                FindClose(dir_handle);
            }
        }
#else
        DIR * dir = nullptr;

        ~state() {
            if (dir) {
                closedir(dir);
            }
        }
#endif
    };

    std::shared_ptr<state> state_;

    void advance() {
        if (!state_) return;
#ifdef _WIN32
        advance_win32();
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
            if (!FindNextFileA(state_->dir_handle, &state_->find_data)) {
                state_.reset();
                return;
            }
        }
    }

    void advance_win32() {
        if (!FindNextFileA(state_->dir_handle, &state_->find_data)) {
            state_.reset();
            return;
        }
        advance_to_valid();
    }
#else
    void advance_posix() {
        if (!state_ || !state_->dir) {
            state_.reset();
            return;
        }
        struct dirent * entry;
        while ((entry = readdir(state_->dir)) != nullptr) {
            if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
                continue;
            }
            state_->current = directory_entry(state_->base_path / path(entry->d_name));
            return;
        }
        state_.reset();
    }
#endif
};

// Free functions for range-based for loop support
inline directory_iterator begin(directory_iterator iter) noexcept { return iter; }
inline directory_iterator end(const directory_iterator &) noexcept { return directory_iterator(); }

} // namespace ggml_fs
