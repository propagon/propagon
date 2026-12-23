// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "PropagonMac.h"

#include "inet/common/ModuleAccess.h"
#include "inet/common/ProtocolTag_m.h"
#include "inet/common/Simsignals.h"
#include "inet/linklayer/common/InterfaceTag_m.h"
#include "inet/networklayer/contract/IInterfaceTable.h"

namespace propagon
{

using namespace inet;

Define_Module(PropagonMac);

void
PropagonMac::initialize(int stage)
{
    MacProtocolBase::initialize(stage);
    if (stage == INITSTAGE_LOCAL)
    {
        m_propagon = getModuleFromPar<Propagon>(par("propagonModule"), this);
    }
}

void
PropagonMac::configureNetworkInterface()
{
    m_number = m_propagon->join(this, par("gateway"), par("phone"));
    networkInterface->setMtu(par("mtu"));
    networkInterface->setWireless(true); // the configurators then put all phones into the network of the gateway
    networkInterface->setBroadcast(false);
    networkInterface->setMulticast(false);
}

bool
PropagonMac::hasAddress(const Ipv4Address& address) const
{
    return networkInterface->getInterfaceTable()->findInterfaceByAddress(L3Address(address)) != nullptr;
}

void
PropagonMac::handleUpperPacket(Packet* packet)
{
    if (packet->getTag<PacketProtocolTag>()->getProtocol() != &Protocol::ipv4)
    {
        EV_WARN << "The protocol stack of Propagon carries IPv4 only" << endl;
        lose(packet, NO_PROTOCOL_FOUND);
        return;
    }
    emit(packetSentToLowerSignal, packet);
    m_propagon->send(this, packet);
}

void
PropagonMac::arrive(Packet* packet, omnetpp::simtime_t delay)
{
    Enter_Method("arrive");
    take(packet);
    if (!isUp())
    {
        lose(packet, INTERFACE_DOWN);
        return;
    }
    emit(packetReceivedFromLowerSignal, packet);
    emit(registerSignal("delay"), delay);
    packet->clearTags();
    packet->addTag<PacketProtocolTag>()->setProtocol(&Protocol::ipv4);
    packet->addTag<DispatchProtocolReq>()->setProtocol(&Protocol::ipv4);
    packet->addTag<InterfaceInd>()->setInterfaceId(networkInterface->getInterfaceId());
    sendUp(packet);
}

void
PropagonMac::lose(Packet* packet, PacketDropReason reason)
{
    Enter_Method("lose");
    take(packet);
    PacketDropDetails details;
    details.setReason(reason);
    emit(packetDroppedSignal, packet, &details);
    delete packet;
}

} // namespace propagon
