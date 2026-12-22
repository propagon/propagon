# Copyright (c) 2026 JuliaSpace LLC
# SPDX-License-Identifier: MIT

build_lib(
  LIBNAME propagon
  SOURCE_FILES
    helper/propagon-helper.cc
    model/propagon-channel.cc
    model/propagon-network.cc
    model/propagon-partner.cc
  HEADER_FILES
    helper/propagon-helper.h
    model/propagon-channel.h
    model/propagon-client.h
    model/propagon-network.h
    model/propagon-partner.h
  LIBRARIES_TO_LINK
    ${libinternet}
    ${libmobility}
    ${libpropagation}
    ${libspectrum}
    ${libvirtual-net-device}
)
