// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "Propagon.h"

#include "PropagonMac.h"

#include "inet/common/ModuleAccess.h"
#include "inet/networklayer/common/EcnTag_m.h"
#include "inet/physicallayer/wireless/common/contract/packetlevel/IRadio.h"
#include "inet/transportlayer/contract/TransportHeaderBase_m.h"

#include <algorithm>
#include <cmath>
#include <iomanip>

namespace propagon
{

using namespace inet;
using omnetpp::cMessage;
using omnetpp::cRuntimeError;
using omnetpp::SimTime;
using omnetpp::simTime;

Define_Module(Propagon);

namespace
{

Vec
vec(const Coord& c)
{
    return {c.x, c.y, c.z};
}

} // namespace

Propagon::~Propagon()
{
    cancelAndDelete(m_next);
    for (auto& [number, packet] : m_packets)
    {
        delete packet;
    }
}

Client&
Propagon::client()
{
    if (!m_client)
    {
        m_client = ask([] { return std::make_unique<Client>("OMNeT++"); });
        m_memory = std::make_unique<Memory>(*m_client, [this] { return places(); });
    }
    return *m_client;
}

void
Propagon::initialize(int stage)
{
    SimpleModule::initialize(stage);
    if (stage == INITSTAGE_LOCAL)
    {
        m_next = new cMessage("Propagon is due");
        client();
        const auto flows = omnetpp::check_and_cast<const omnetpp::cValueMap*>(par("flows").objectValue());
        for (const auto& [port, flow] : flows->getFields())
        {
            const auto& names = client().flows;
            const auto it = std::find(names.begin(), names.end(), flow.stdstringValue());
            if (it == names.end())
            {
                throw cRuntimeError(this, "The network in Propagon has no flow \"%s\"", flow.stringValue());
            }
            m_ports[std::stoi(port)] = it - names.begin();
        }
        const std::string log = par("packetLog");
        if (!log.empty())
        {
            m_log.open(log);
        }
    }
    else if (stage == INITSTAGE_LAST && (m_gateway || !m_phones.empty()))
    {
        const uint32_t phones = m_phones.size();
        if (!m_gateway || phones != client().users || std::count(m_phones.begin(), m_phones.end(), nullptr))
        {
            throw cRuntimeError(this, "The network in Propagon has %u phones; here are %u with a PropagonInterface, "
                                "and %s that is the gateway (there must be one with gateway = true)",
                                client().users, phones, m_gateway ? "one" : "none");
        }
        m_places.resize(phones, Coord(NAN, NAN, NAN));
        scheduleAt(simTime(), m_next);
    }
}

// Channels

Propagon::End
Propagon::end(const IMobility* mobility, const Coord& at)
{
    const auto module = omnetpp::check_and_cast<const omnetpp::cModule*>(mobility);
    const auto node = findContainingNode(module) ? findContainingNode(module) : module;
    const auto known = m_numbers.find(node->getId());
    if (known != m_numbers.end())
    {
        m_nodes[known->second] = module->getId();
        return {known->second, at};
    }
    const std::string path = node->getFullPath();
    uint32_t number = 2166136261U; // FNV-1a, without the name of the network
    for (size_t i = path.find('.') + 1; i < path.size(); ++i)
    {
        number = (number ^ static_cast<uint8_t>(path[i])) * 16777619U;
    }
    for (const auto other = m_nodes.find(number); m_nodes.count(number) && getSimulation()->getModule(other->second);)
    {
        ++number;
    }
    m_numbers[node->getId()] = number;
    m_nodes[number] = module->getId();
    return {number, at};
}

Propagon::End
Propagon::end(const physicallayer::IRadio* radio, int id, const Coord& at)
{
    if (radio)
    {
        const auto e = end(radio->getAntenna()->getMobility(), at);
        m_radios[id] = e.node;
        return e;
    }
    const auto known = m_radios.find(id);
    return {known == m_radios.end() ? 0x80000000U + id : known->second, at};
}

std::map<uint32_t, Vec>
Propagon::places() const
{
    std::map<uint32_t, Vec> out;
    for (const auto& [number, id] : m_nodes)
    {
        if (const auto mobility = dynamic_cast<IMobility*>(getSimulation()->getModule(id)))
        {
            out[number] = vec(mobility->getCurrentPosition());
        }
    }
    return out;
}

Gain
Propagon::gain(const End& a, const End& b, double frequency)
{
    client();
    return ask([&] { return m_memory->gain({a.node, b.node, vec(a.at), vec(b.at)}, simTime().dbl(), frequency); });
}

std::vector<Ray>
Propagon::rays(const End& a, const End& b, double frequency)
{
    client();
    return ask([&] { return m_memory->rays({a.node, b.node, vec(a.at), vec(b.at)}, simTime().dbl(), frequency); });
}

// The 5G network

int
Propagon::join(PropagonMac* mac, bool gateway, int phone)
{
    if (!client().hasNetwork)
    {
        throw cRuntimeError(this, "This co-simulation has no network: CoSimulation(network=...) in Propagon");
    }
    if (gateway)
    {
        if (m_gateway)
        {
            throw cRuntimeError(mac, "The gateway of the 5G network is %s already", m_gateway->getFullPath().c_str());
        }
        m_gateway = mac;
        return -1;
    }
    const size_t number = phone < 0 ? m_phones.size() : phone;
    m_phones.resize(std::max(m_phones.size(), number + 1), nullptr);
    if (m_phones[number])
    {
        throw cRuntimeError(mac, "%s is phone %d already", m_phones[number]->getFullPath().c_str(), (int)number);
    }
    m_phones[number] = mac;
    return number;
}

int
Propagon::findPhone(const Ipv4Address& address)
{
    const auto known = m_addresses.find(address);
    if (known != m_addresses.end() && m_phones[known->second]->hasAddress(address))
    {
        return known->second;
    }
    for (size_t i = 0; i < m_phones.size(); ++i)
    {
        if (m_phones[i]->hasAddress(address))
        {
            m_addresses[address] = i;
            return i;
        }
    }
    return -1;
}

std::vector<uint8_t>
Propagon::bytesOf(const Packet* packet, const Ipv4Header& ip)
{
    if (ip.getChecksumMode() == CHECKSUM_COMPUTED)
    {
        try
        {
            return packet->peekDataAsBytes()->getBytes();
        }
        catch (const cRuntimeError&)
        {
            // a header further in without a checksum
        }
    }
    // Without checksums INET writes no bytes. The network needs the header of
    // IP, the ports and the length; the rest are zeros.
    std::vector<uint8_t> out(packet->getByteLength());
    const auto put = [&out](size_t at, unsigned value) {
        out.at(at) = value >> 8;
        out.at(at + 1) = value;
    };
    const size_t head = ip.getHeaderLength().get<B>();
    out.at(0) = 0x40 | head / 4;
    out.at(1) = ip.getTypeOfService();
    put(2, out.size());
    put(4, ip.getIdentification());
    put(6, (ip.getDontFragment() << 14) | (ip.getMoreFragments() << 13) | ip.getFragmentOffset() / 8);
    out.at(8) = ip.getTimeToLive();
    out.at(9) = ip.getProtocolId();
    for (int i = 0; i < 4; ++i)
    {
        out.at(12 + i) = ip.getSrcAddress().getDByte(i);
        out.at(16 + i) = ip.getDestAddress().getDByte(i);
    }
    unsigned sum = 0;
    for (size_t i = 0; i < head; i += 2)
    {
        sum += out.at(i) << 8 | out.at(i + 1);
    }
    while (sum >> 16)
    {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    put(10, ~sum);
    if (ip.getFragmentOffset() == 0 && out.size() >= head + 4)
    {
        const auto next = packet->peekDataAt(ip.getChunkLength(), b(-1), Chunk::PF_ALLOW_ALL);
        if (const auto ports = dynamicPtrCast<const TransportHeaderBase>(next))
        {
            put(head, ports->getSourcePort());
            put(head + 2, ports->getDestinationPort());
        }
    }
    return out;
}

uint16_t
Propagon::flowOf(const std::vector<uint8_t>& bytes) const
{
    const size_t head = 4 * (bytes[0] & 15);
    const bool first = !((bytes[6] & 31) || bytes[7]); // only the first fragment has the ports
    if (!m_ports.empty() && first && (bytes[9] == 6 || bytes[9] == 17) && bytes.size() >= head + 4)
    {
        for (const size_t i : {head, head + 2})
        {
            const auto it = m_ports.find(bytes[i] << 8 | bytes[i + 1]);
            if (it != m_ports.end())
            {
                return it->second;
            }
        }
    }
    return 0;
}

void
Propagon::send(PropagonMac* from, Packet* packet)
{
    Enter_Method("send");
    take(packet);
    const auto& ip = packet->peekAtFront<Ipv4Header>();
    const bool uplink = from != m_gateway;
    const int phone = uplink ? from->number() : findPhone(ip->getDestAddress());
    if (phone < 0)
    {
        EV_WARN << "No phone has the address " << ip->getDestAddress() << endl;
        from->lose(packet, ADDRESS_RESOLUTION_FAILED);
        return;
    }
    const auto bytes = bytesOf(packet, *ip);
    const double now = simTime().dbl();
    m_packets[client().send(phone, uplink, bytes.data(), bytes.size(), now, flowOf(bytes))] = packet;
    if (m_log.is_open())
    {
        m_log << "S " << simTime().inUnit(omnetpp::SIMTIME_PS) << " " << phone << " " << uplink << " " << std::hex;
        for (const auto x : bytes)
        {
            m_log << std::setw(2) << std::setfill('0') << static_cast<int>(x);
        }
        m_log << std::dec << "\n";
    }
    m_due = client().due(now, m_due);
    exchangeAt(m_due);
}

void
Propagon::exchangeAt(double time)
{
    cancelEvent(m_next);
    if (!std::isfinite(time))
    {
        return;
    }
    SimTime at = time;
    while (at.dbl() < time) // the clock has ticks: not before `time`
    {
        at = SimTime::fromRaw(at.raw() + 1);
    }
    scheduleAt(std::max(at, simTime()), m_next);
}

void
Propagon::handleMessage(cMessage*)
{
    exchange();
}

void
Propagon::exchange()
{
    if (client().wantsPositions)
    {
        for (size_t i = 0; i < m_phones.size(); ++i)
        {
            const auto mobility = dynamic_cast<IMobility*>(m_phones[i]->node()->getSubmodule("mobility"));
            if (!mobility)
            {
                throw cRuntimeError(this, "The network in Propagon asks where the phones are: %s needs mobility",
                                    m_phones[i]->node()->getFullPath().c_str());
            }
            const auto& at = mobility->getCurrentPosition();
            if (at != m_places[i])
            {
                client().place(i, vec(at));
                m_places[i] = at;
            }
        }
    }
    std::vector<Event> events;
    m_due = ask([&] { return client().advance(simTime().dbl(), events); });
    // what is still to come comes after now, also if a tick of the clock is too long to say so
    m_due = std::max(m_due, SimTime::fromRaw(simTime().raw() + 1).dbl());
    exchangeAt(m_due);
    for (const auto& e : events)
    {
        const auto it = m_packets.find(e.number);
        ASSERT(it != m_packets.end());
        const auto packet = it->second;
        m_packets.erase(it);
        const auto phone = m_phones[e.user];
        if (e.what == Event::DROPPED)
        {
            (e.uplink ? phone : m_gateway)->lose(packet, OTHER_PACKET_DROP);
            continue;
        }
        if (e.what == Event::MARKED)
        {
            const auto ip = packet->removeAtFront<Ipv4Header>();
            ip->setEcn(IP_ECN_CE);
            ip->updateChecksum();
            packet->insertAtFront(ip);
        }
        if (m_log.is_open())
        {
            m_log << "A " << simTime().inUnit(omnetpp::SIMTIME_PS) << " " << e.user << " " << e.uplink << " "
                  << packet->getByteLength() << "\n";
        }
        (e.uplink ? m_gateway : phone)->arrive(packet, e.delay);
    }
}

void
Propagon::finish()
{
    if (m_gateway)
    {
        std::vector<Event> events; // the simulation is over, nobody waits for them
        ask([&] { return client().advance(simTime().dbl(), events); });
        const auto states = ask([&] { return client().state(); });
        for (size_t i = 0; i < states.size(); ++i)
        {
            m_phones[i]->recordScalar("cell", states[i].cell);
            m_phones[i]->recordScalar("rsrp", states[i].rsrp, "dBm");
            m_phones[i]->recordScalar("sinr", states[i].sinr, "dB");
        }
    }
    ask([&] { client().close(); });
}

} // namespace propagon
