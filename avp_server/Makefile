CUR_DIR=$(shell pwd)
MAIN_DIR = $(CUR_DIR)/../../../../../
include $(CUR_DIR)/../sample_cfg.mak

CUR_SRCS := $(wildcard $(CUR_DIR)/src/*.cpp)
TARGET := avp_server

TARGET_PATH := $(PWD)

# target source
OBJS  += $(CUR_SRCS:%.cpp=%.o)

CFLAGS += -I$(CUR_DIR)/src
CFLAGS += -I$(CUR_DIR)/../third_party/json/include
CFLAGS += -I$(CUR_DIR)/../third_party/cpp-httplib
CFLAGS += $(COMM_INC)
CFLAGS += -g
CFLAGS += -fPIC -no-pie -DCPPHTTPLIB_THREAD_POOL_MAX_NUM=2U -DOT_AVP_NPU_BOARD_VERSION=\"${BUILD_VERSION}\"

CXXFLAGS += -I$(CUR_DIR)/src
CXXFLAGS += -I$(CUR_DIR)/../third_party/json/include
CXXFLAGS += -I$(CUR_DIR)/../third_party/cpp-httplib
CXXFLAGS += $(COMM_INC)
CXXFLAGS += -g
CXXFLAGS += -fPIC -no-pie -DCPPHTTPLIB_THREAD_POOL_MAX_NUM=2U -DOT_AVP_NPU_BOARD_VERSION=\"${BUILD_VERSION}\"

DEP_LIBS += $(SYS_LIBS)
DEP_LIBS += $(NPU_LIBS)
DEP_LIBS += $(LIBS_LD_CFLAGS)

.PHONY : clean all

all: $(TARGET)

$(TARGET):$(OBJS)
	$(CC) $(CFLAGS) $(CXXFLAGS) -lpthread -lm -o $(TARGET_PATH)/$@ $^ -Wl,--start-group $(DEP_LIBS) $(REL_LIB)/libsecurec.a  -Wl,--end-group

clean:
	@rm -f $(TARGET_PATH)/$(TARGET)
	@rm -f $(OBJS)
