# Copyright (c) 2026 JuliaSpace LLC
# SPDX-License-Identifier: MIT

build_lib_example(
  NAME propagon-channel
  SOURCE_FILES propagon-channel.cc
  LIBRARIES_TO_LINK ${libpropagon}
)

if((applications IN_LIST ns3-all-enabled-modules) AND (point-to-point IN_LIST ns3-all-enabled-modules))
  build_lib_example(
    NAME propagon-phones
    SOURCE_FILES propagon-phones.cc
    LIBRARIES_TO_LINK
      ${libapplications}
      ${libpoint-to-point}
      ${libpropagon}
  )
endif()

if((applications IN_LIST ns3-all-enabled-modules) AND (wifi IN_LIST ns3-all-enabled-modules))
  build_lib_example(
    NAME propagon-wifi
    SOURCE_FILES propagon-wifi.cc
    LIBRARIES_TO_LINK
      ${libapplications}
      ${libpropagon}
      ${libwifi}
  )
endif()

if(nr IN_LIST ns3-all-enabled-modules)
  build_lib_example(
    NAME propagon-nr
    SOURCE_FILES propagon-nr.cc
    LIBRARIES_TO_LINK
      ${libnr}
      ${libpropagon}
  )
endif()
