CC ?= /usr/bin/gcc
# CFLAGS += -O3 -mtune=native -fomit-frame-pointer -fwrapv -Wall -Wextra -Wpedantic -fno-tree-vectorize
# CFLAGS += -O3 -march=armv8.2-a+crypto+sha3+simd -mtune=cortex-a72 -fomit-frame-pointer -fwrapv -Wall -Wextra -Wpedantic -fno-tree-vectorize
# doesnt throw error on compile but fails at runtime for armv9.4-a
CFLAGS += -O3 -g -march=armv9-a+sve2p1+crypto+sve2-sha3 -fomit-frame-pointer -fwrapv -Wall -Wextra -Wpedantic

RM = /bin/rm

CXXFLAGS += $(CFLAGS) -std=c++11 -I/usr/local/include
LDFLAGS += -I/usr/local/include -L/usr/local/lib -lbenchmark -lpthread

SOURCES = fips202xN.c fips202x2.c fips202.c
HEADERS = fips202xN.h fips202x2.h fips202.h


.PHONY: all shared clean

all: \
	benchmark_speed \
	benchmark_valid

shared: \
	libsha3xN_SVE2.so \
	libsha3x2_neon.so \
	libsha3.so

benchmark_valid: fips202xN.c fips202x2.c fips202.c benchmark_valid.c
	$(CC) $(CFLAGS) $(SOURCES) benchmark_valid.c -o benchmark_valid


benchmark_speed: fips202xN.c fips202x2.c fips202.c benchmark_speed.cxx
# benchmark: fips202x2.c fips202.c benchmark.cxx
	c++ $(CXXFLAGS) $(SOURCES) benchmark_speed.cxx -o $@ $(LDFLAGS) -O3


libsha3xN_SVE2.so: fips202x2.c fips202x2.h
	$(CC) -shared -fPIC $(CFLAGS) fips202x2.c -o libsha3xN_SVE2.so

libsha3x2_neon.so: fips202x2.c fips202x2.h
	$(CC) -shared -fPIC $(CFLAGS) fips202x2.c -o libsha3x2_neon.so

libsha3.so: fips202.c fips202.h
	$(CC) -shared -fPIC $(CFLAGS) fips202.c -o libsha3.so

clean:
	-$(RM) -rf *.gcno *.gcda *.lcov *.o *.so
	-$(RM) -rf benchmark_speed
	-$(RM) -rf benchmark_valid
	-$(RM) -rf libsha3xN_SVE2.so
	-$(RM) -rf libsha3x2_neon.so
	-$(RM) -rf libsha3.so



