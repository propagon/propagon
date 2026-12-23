// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "propagon-network.h"

#include "propagon-partner.h"

#include "ns3/ipv4-header.h"
#include "ns3/ipv4.h"
#include "ns3/log.h"
#include "ns3/node.h"

#include <algorithm>

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("PropagonNetwork");
NS_OBJECT_ENSURE_REGISTERED(PropagonNetwork);

namespace
{
constexpr uint16_t IPV4 = 0x0800; // EtherType
} // namespace

TypeId
PropagonNetwork::GetTypeId()
{
    static TypeId tid = TypeId("ns3::PropagonNetwork")
                            .SetParent<Object>()
                            .SetGroupName("Propagon")
                            .AddConstructor<PropagonNetwork>()
                            .AddTraceSource("Sent",
                                            "A packet enters the network.",
                                            MakeTraceSourceAccessor(&PropagonNetwork::m_sent),
                                            "ns3::PropagonNetwork::PacketTracedCallback")
                            .AddTraceSource("Arrived",
                                            "A packet has crossed the network.",
                                            MakeTraceSourceAccessor(&PropagonNetwork::m_arrived),
                                            "ns3::PropagonNetwork::PacketTracedCallback")
                            .AddTraceSource("Dropped",
                                            "The network has given up or lost a packet.",
                                            MakeTraceSourceAccessor(&PropagonNetwork::m_dropped),
                                            "ns3::PropagonNetwork::PacketTracedCallback");
    return tid;
}

PropagonNetwork::PropagonNetwork()
{
    auto& client = PropagonPartner::Get().Client();
    NS_ABORT_MSG_IF(!client.hasNetwork, "This co-simulation has no network: CoSimulation(network=...) in Propagon");
}

void
PropagonNetwork::DoDispose()
{
    m_next.Cancel();
    m_gateway = nullptr;
    m_phones.clear();
    m_packets.clear();
    Object::DoDispose();
}

void
PropagonNetwork::SetGateway(Ptr<VirtualNetDevice> device)
{
    m_gateway = device;
    device->SetSendCallback(MakeCallback(&PropagonNetwork::Down, this));
}

void
PropagonNetwork::AddPhone(Ptr<VirtualNetDevice> device)
{
    const uint32_t phone = m_phones.size();
    m_phones.push_back(device);
    device->SetSendCallback(MakeCallback(&PropagonNetwork::Up, this).Bind(phone));
}

void
PropagonNetwork::AssignPort(uint16_t port, const std::string& flow)
{
    const auto& flows = PropagonPartner::Get().Client().flows;
    const auto it = std::find(flows.begin(), flows.end(), flow);
    NS_ABORT_MSG_IF(it == flows.end(), "The network in Propagon has no flow " << flow);
    m_ports[port] = it - flows.begin();
}

void
PropagonNetwork::DoInitialize()
{
    auto& partner = PropagonPartner::Get();
    NS_ABORT_MSG_IF(m_phones.size() != partner.Client().users,
                    "The network in Propagon has " << partner.Client().users << " phones, this simulation "
                                                   << m_phones.size());
    partner.AtEnd(MakeCallback(&PropagonNetwork::Last, this));
    m_places.resize(m_phones.size(), Vector(NAN, NAN, NAN));
    m_next = Simulator::ScheduleNow(&PropagonNetwork::Exchange, this);
    Object::DoInitialize();
}

int
PropagonNetwork::FindPhone(Ipv4Address address)
{
    const auto known = m_addresses.find(address);
    if (known != m_addresses.end())
    {
        return known->second;
    }
    for (uint32_t i = 0; i < m_phones.size(); ++i)
    {
        const auto ip = m_phones[i]->GetNode()->GetObject<Ipv4>();
        if (ip && ip->GetInterfaceForAddress(address) >= 0)
        {
            m_addresses[address] = i;
            return i;
        }
    }
    return -1;
}

bool
PropagonNetwork::Down(Ptr<Packet> packet, const Address&, const Address&, uint16_t protocol)
{
    Ipv4Header ip;
    if (protocol != IPV4 || !packet->PeekHeader(ip))
    {
        return false;
    }
    const int phone = FindPhone(ip.GetDestination());
    if (phone < 0)
    {
        NS_LOG_WARN("no phone has the address " << ip.GetDestination());
        return false;
    }
    return Send(packet, phone, false, protocol);
}

bool
PropagonNetwork::Up(uint32_t phone, Ptr<Packet> packet, const Address&, const Address&, uint16_t protocol)
{
    return Send(packet, phone, true, protocol);
}

bool
PropagonNetwork::Send(Ptr<Packet> packet, uint32_t phone, bool uplink, uint16_t protocol)
{
    if (protocol != IPV4) // the protocol stack of Propagon carries IPv4
    {
        NS_LOG_WARN("a packet of protocol " << protocol << " is no IPv4 packet");
        return false;
    }
    std::vector<uint8_t> bytes(packet->GetSize());
    packet->CopyData(bytes.data(), bytes.size());
    uint16_t flow = 0;
    const size_t head = 4 * (bytes[0] & 15);
    const bool first = !((bytes[6] & 31) || bytes[7]); // only the first fragment has the ports
    if (!m_ports.empty() && first && (bytes[9] == 6 || bytes[9] == 17) && bytes.size() >= head + 4)
    {
        for (const size_t i : {head + 2, head})
        {
            const auto it = m_ports.find(bytes[i] << 8 | bytes[i + 1]);
            flow = it == m_ports.end() ? flow : it->second;
        }
    }
    auto& partner = PropagonPartner::Get();
    const double now = Simulator::Now().GetSeconds();
    const auto number = partner.Client().send(phone, uplink, bytes.data(), bytes.size(), now, flow);
    m_packets[number] = packet->Copy();
    m_sent(phone, uplink, packet, Time(0));
    m_due = partner.Client().due(now, m_due);
    ExchangeAt(m_due);
    return true;
}

void
PropagonNetwork::ExchangeAt(double time)
{
    m_next.Cancel();
    if (!std::isfinite(time))
    {
        return;
    }
    Time at = Seconds(time);
    while (at.GetSeconds() < time) // the clock of ns-3 has ticks: not before `time`
    {
        at += TimeStep(1);
    }
    m_next = Simulator::Schedule(Max(at - Simulator::Now(), Time(0)), &PropagonNetwork::Exchange, this);
}

void
PropagonNetwork::Exchange()
{
    auto& partner = PropagonPartner::Get();
    auto& client = partner.Client();
    const Time now = Simulator::Now();
    if (client.wantsPositions)
    {
        for (uint32_t i = 0; i < m_phones.size(); ++i)
        {
            const auto m = m_phones[i]->GetNode()->GetObject<MobilityModel>();
            NS_ABORT_MSG_IF(!m, "The network in Propagon asks where the phones are: phone " << i
                                                                                          << " needs a mobility model");
            const auto p = m->GetPosition();
            if (p != m_places[i])
            {
                client.place(i, {p.x, p.y, p.z});
                m_places[i] = p;
            }
        }
    }
    std::vector<propagon::Event> events;
    m_due = partner.Ask([&] { return client.advance(now.GetSeconds(), events); });
    // what is still to come comes after now, also if a tick of the clock is too long to say so
    m_due = std::max(m_due, (now + TimeStep(1)).GetSeconds());
    ExchangeAt(m_due);
    for (const auto& e : events)
    {
        const auto it = m_packets.find(e.number);
        NS_ASSERT_MSG(it != m_packets.end(), "Propagon returned an unknown packet");
        auto packet = it->second;
        m_packets.erase(it);
        if (e.what == propagon::Event::DROPPED)
        {
            m_dropped(e.user, e.uplink, packet, Seconds(e.delay));
            continue;
        }
        if (e.what == propagon::Event::MARKED)
        {
            Ipv4Header ip;
            packet->PeekHeader(ip);
            if (Node::ChecksumEnabled())
            {
                ip.EnableChecksum();
            }
            packet->RemoveHeader(ip);
            ip.SetEcn(Ipv4Header::ECN_CE);
            packet->AddHeader(ip);
        }
        m_arrived(e.user, e.uplink, packet, Seconds(e.delay));
        const auto from = e.uplink ? m_phones[e.user] : m_gateway;
        const auto to = e.uplink ? m_gateway : m_phones[e.user];
        to->Receive(packet, IPV4, from->GetAddress(), to->GetAddress(), NetDevice::PACKET_HOST);
    }
}

void
PropagonNetwork::Last()
{
    m_next.Cancel();
    auto& partner = PropagonPartner::Get();
    std::vector<propagon::Event> events; // the simulation is over, nobody waits for them
    partner.Ask([&] { return partner.Client().advance(Simulator::Now().GetSeconds(), events); });
}

std::vector<propagon::State>
PropagonNetwork::GetState()
{
    auto& partner = PropagonPartner::Get();
    return partner.Ask([&] { return partner.Client().state(); });
}

} // namespace ns3
