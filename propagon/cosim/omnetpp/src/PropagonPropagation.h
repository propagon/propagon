// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#ifndef PROPAGON_PROPAGONPROPAGATION_H
#define PROPAGON_PROPAGONPROPAGATION_H

#include "Propagon.h"

#include "inet/physicallayer/wireless/common/base/packetlevel/PropagationBase.h"

namespace propagon
{

/// Delays from the channel of Propagon; see PropagonPropagation.ned.
class PropagonPropagation : public inet::physicallayer::PropagationBase
{
  public:
    const inet::physicallayer::IArrival* computeArrival(const inet::physicallayer::ITransmission* transmission,
                                                        inet::IMobility* mobility) const override;

  protected:
    void initialize(int stage) override;

  private:
    Propagon* m_propagon = nullptr;
    double m_frequency = 0;
};

} // namespace propagon

#endif // PROPAGON_PROPAGONPROPAGATION_H
