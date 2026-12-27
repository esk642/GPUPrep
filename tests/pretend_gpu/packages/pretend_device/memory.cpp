// 가짜 VRAM. 할당 하나하나의 양옆에 건드리면 멈추는 벽을 세우고, 커널이 벽을 건드리면 파이썬에 알린다.
//
// 진짜 GPU는 배열의 끝을 넘어 읽어도 대개 옆의 데이터를 조용히 돌려준다. 여기서는 끝에 바로 벽이 있어서
// 한 칸만 넘어도 걸린다. 앞쪽의 남는 자리에는 표식을 채워 두고 달라졌는지 본다.
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <sys/mman.h>
#include <ucontext.h>

namespace {
constexpr size_t PAGE = 4096;
// 벽이 넓어야 몇 칸 건너뛰어 넘은 것도 걸린다. 주소만 차지하고 메모리는 쓰지 않는다.
constexpr size_t WALL = 1 << 20;
// 해제한 자리는 이만큼 다시 쓰지 않는다. 바로 다시 쓰면 해제한 뒤에 쓰는 버그가 드러나지 않는다.
constexpr size_t RESTING = 256;
constexpr unsigned char GARBAGE = 0xA5, MARK = 0x5C;

struct Place {
    size_t size;
    char *region;   // 벽까지 포함한 전체
    size_t length;
    char *body;     // 벽 사이의 쓸 수 있는 자리
    size_t room;
};
std::map<uintptr_t, Place> live;
std::deque<std::pair<uintptr_t, Place>> resting;
std::mutex lock;

bool marks_are_intact(uintptr_t start, const Place &place, size_t most) {
    const char *begin = reinterpret_cast<const char *>(start), *end = begin + place.size;
    const char *last = place.body + place.room;
    size_t before = begin - place.body, after = last - end;
    before = before < most ? before : most;
    after = after < most ? after : most;
    for (size_t i = 1; i <= before; ++i) if ((unsigned char)begin[-(long)i] != MARK) return false;
    for (size_t i = 0; i < after; ++i) if ((unsigned char)end[i] != MARK) return false;
    return true;
}

// 커널은 한 번에 하나만 돈다. 진짜 GPU도 명령 줄이 하나면 그렇다.
std::mutex running;
thread_local sigjmp_buf *back = nullptr;
thread_local siginfo_t what;
thread_local int wrote;
const int SIGNALS[] = {SIGSEGV, SIGBUS, SIGFPE, SIGILL};
struct sigaction earlier[4];

void on_signal(int signal, siginfo_t *info, void *context) {
    if (back) {
        what = *info;
        wrote = 0;
#if defined(__x86_64__)
        wrote = (static_cast<ucontext_t *>(context)->uc_mcontext.gregs[REG_ERR] >> 1) & 1;
#endif
        siglongjmp(*back, signal);
    }
    // 커널 밖에서 난 일이다. 원래 처리하던 쪽에 돌려준다.
    for (int i = 0; i < 4; ++i) if (SIGNALS[i] == signal) sigaction(signal, &earlier[i], nullptr);
}

void listen() {
    struct sigaction ours, now;
    memset(&ours, 0, sizeof ours);
    ours.sa_sigaction = on_signal;
    ours.sa_flags = SA_SIGINFO | SA_NODEFER;
    for (int i = 0; i < 4; ++i) {
        sigaction(SIGNALS[i], nullptr, &now);
        if ((now.sa_flags & SA_SIGINFO) && now.sa_sigaction == on_signal) continue;
        earlier[i] = now;
        sigaction(SIGNALS[i], &ours, nullptr);
    }
}
}  // namespace

extern "C" {

// at_start면 앞쪽 벽에, 아니면 뒤쪽 벽에 붙인다.
void *device_allocate(size_t size, int at_start) {
    const size_t room = (size + PAGE - 1) / PAGE * PAGE, length = room + 2 * WALL;
    char *region = (char *)mmap(nullptr, length, PROT_NONE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (region == MAP_FAILED) return nullptr;
    char *body = region + WALL;
    if (mprotect(body, room, PROT_READ | PROT_WRITE)) { munmap(region, length); return nullptr; }
    char *start = at_start ? body : body + room - size;
    memset(body, MARK, start - body);
    memset(start, GARBAGE, size);
    memset(start + size, MARK, body + room - start - size);
    std::lock_guard<std::mutex> guard(lock);
    live[(uintptr_t)start] = {size, region, length, body, room};
    return start;
}

// 표식이 망가져 있으면 1, 모르는 주소면 2.
int device_free(void *pointer) {
    std::lock_guard<std::mutex> guard(lock);
    auto found = live.find((uintptr_t)pointer);
    if (found == live.end()) return 2;
    Place place = found->second;
    const int broken = !marks_are_intact(found->first, place, PAGE);
    // 메모리는 돌려주고 주소만 막아 둔다.
    mmap(place.region, place.length, PROT_NONE,
         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    resting.push_back(*found);
    live.erase(found);
    if (resting.size() > RESTING) {
        munmap(resting.front().second.region, resting.front().second.length);
        resting.pop_front();
    }
    return broken;
}

// 이 주소부터 할당이 끝날 때까지 몇 바이트인지. 살아 있는 할당 안이 아니면 -1.
long long device_left(uintptr_t address) {
    std::lock_guard<std::mutex> guard(lock);
    auto after = live.upper_bound(address);
    if (after == live.begin()) return -1;
    auto found = std::prev(after);
    const uintptr_t end = found->first + found->second.size;
    return address <= end ? (long long)(end - address) : -1;
}

// 이 주소에 가장 가까운 할당. 0 모름, 1 살아 있음, 2 해제됨. 크기와 그 시작에서의 거리를 적는다.
int device_near(uintptr_t address, long long *size, long long *distance) {
    std::lock_guard<std::mutex> guard(lock);
    auto holds = [&](uintptr_t start, const Place &place) {
        const uintptr_t region = (uintptr_t)place.region;
        if (address < region || address >= region + place.length) return false;
        *size = place.size;
        *distance = (long long)(address - start);
        return true;
    };
    for (auto &[start, place] : live) if (holds(start, place)) return 1;
    for (auto &[start, place] : resting) if (holds(start, place)) return 2;
    return 0;
}

// 이 주소들이 가리키는 할당 중 표식이 망가진 것의 크기. 없으면 -1. 살아 있는 할당을 모두 보면 할당이
// 수천 개일 때 커널을 도는 것보다 오래 걸린다. 나머지는 해제할 때 본다.
long long device_broken(const uintptr_t *addresses, int count) {
    std::lock_guard<std::mutex> guard(lock);
    for (int i = 0; i < count; ++i) {
        auto after = live.upper_bound(addresses[i]);
        if (after == live.begin()) continue;
        auto &[start, place] = *std::prev(after);
        if (marks_are_intact(start, place, 64)) continue;
        // 한 번 알린 것을 되풀이하지 않게 표식을 고쳐 둔다.
        const uintptr_t end = start + place.size;
        memset(place.body, MARK, start - (uintptr_t)place.body);
        memset((char *)end, MARK, (uintptr_t)place.body + place.room - end);
        return place.size;
    }
    return -1;
}

typedef void (*Kernel)(void **, long long, int, int);

// 커널을 돌린다. 끝까지 돌면 0, 아니면 신호의 번호. 어디를 건드렸는지와 쓰다가 그랬는지도 적는다.
int device_run(Kernel kernel, void **arguments, long long blocks, int block, int order,
               uintptr_t *address, int *writing) {
    std::lock_guard<std::mutex> guard(running);
    listen();
    sigjmp_buf here;
    const int signal = sigsetjmp(here, 1);
    if (!signal) {
        back = &here;
        kernel(arguments, blocks, block, order);
    }
    back = nullptr;
    *address = (uintptr_t)what.si_addr;
    *writing = wrote;
    return signal;
}
}
