# Reply templates for the chatbot.
# Edit the sentences here to change what the bot says. Each intent has an English ("en"),
# Malay ("ms") and Chinese ("ch") version. "{...}" parts are filled in by chatbot.py.

# 2. Reply templates: one answer per intent, in three languages
# Edit these sentences to match your own wording. "{...}" parts are filled in by code.
REPLIES = {
    "property_search": {
        "en": "Tell me the area and your maximum rent, for example: room in Setapak under RM900.",
        "ms": "Beritahu saya kawasan dan bajet maksimum anda, contohnya: bilik di Setapak bawah RM900.",
        "ch": "请告诉我地区和最高租金，例如：Setapak RM900以下的房子。"},
    "price_inquiry": {
        "en": "Tell me the area and your budget and I will show the cheapest listings, for example: Cheras under RM1000.",
        "ms": "Beritahu kawasan dan bajet anda, saya akan tunjukkan senarai paling murah, contohnya: Cheras bawah RM1000.",
        "ch": "请告诉我地区和预算，我会列出最便宜的房源，例如：Cheras RM1000以下。"},
    "room_only_inquiry": {
        "en": "My listings are whole units (apartments and condos), so I cannot confirm single rooms. Tell me an area and budget and I will show small units with 1 to 2 rooms.",
        "ms": "Senarai saya ialah unit penuh (apartmen dan kondominium), jadi saya tidak dapat sahkan bilik tunggal. Beritahu kawasan dan bajet, saya tunjukkan unit kecil 1 hingga 2 bilik.",
        "ch": "我的房源是整套单位（公寓和共管公寓），无法确认单间出租。告诉我地区和预算，我会列出1到2房的小单位。"},
    "deposit_inquiry": {
        "en": "A common arrangement is 2 months rent plus 1 month for utilities (often called 2+1), but it can be different. The real amount depends on the owner and your signed agreement, so confirm it before paying.",
        "ms": "Susunan biasa ialah deposit 2 bulan sewa dan 1 bulan untuk utiliti (dipanggil 2+1), tetapi boleh berbeza. Jumlah sebenar bergantung pada tuan rumah dan perjanjian anda, jadi sahkan sebelum membayar.",
        "ch": "常见做法是2个月租金加1个月水电押金（俗称2+1），但可能不同。实际金额取决于房东和你签的合约，付款前请先确认。"},
    "utilities_inquiry": {
        "en": "My listings do not say whether water, electricity or internet bills are included. Please ask the owner before you decide.",
        "ms": "Senarai saya tidak menyatakan sama ada bil air, elektrik atau internet termasuk. Sila tanya tuan rumah sebelum membuat keputusan.",
        "ch": "我的房源资料没有说明水电网费是否包含在租金里，决定之前请先问房东。"},
    "tenancy_terms": {
        "en": "A tenancy agreement should be stamped through e-Duti Setem on LHDN's MyTax within 30 days of signing. The duty depends on your rent and how long the tenancy is, so use LHDN's calculator. General information only, not legal advice. Last checked: 25 Nov 2026.",
        "ms": "Perjanjian sewa perlu disetemkan melalui e-Duti Setem di MyTax LHDN dalam masa 30 hari selepas ditandatangani. Duti bergantung pada sewa dan tempoh penyewaan, jadi gunakan kalkulator LHDN. Maklumat umum sahaja, bukan nasihat undang-undang. Disemak: 25 Nov 2026.",
        "ch": "租约应在签署后30天内，通过LHDN的MyTax e-Duti Setem缴付印花税。税额取决于租金和租期，请使用LHDN的计算器。以上仅为一般信息，并非法律建议。最后核查：2026年11月25日。"},
    "viewing_request": {
        "en": "I cannot book viewings. Please contact the owner or agent from the listing, and ask whether any viewing fee applies.",
        "ms": "Saya tidak boleh menempah lawatan. Sila hubungi tuan rumah atau ejen, dan tanya sama ada ada bayaran untuk melawat.",
        "ch": "我无法预约看房。请联系房东或中介，并问清楚看房是否收费。"},
    "availability_inquiry": {
        "en": "A listing may already be rented out. Please confirm with the owner that it is still available and when you can move in.",
        "ms": "Sesuatu senarai mungkin sudah disewa. Sila sahkan dengan tuan rumah bahawa ia masih ada dan bila anda boleh masuk.",
        "ch": "房源可能已经租出去了，请向房东确认是否还有空房以及何时可以入住。"},
    "negotiation_request": {
        "en": "I cannot tell if an owner will lower the rent. You can ask politely, for example by offering a longer tenancy.",
        "ms": "Saya tidak tahu sama ada tuan rumah akan kurangkan sewa. Anda boleh tanya dengan sopan, contohnya tawarkan tempoh sewa yang lebih panjang.",
        "ch": "我无法知道房东是否愿意降价。你可以礼貌地询问，例如提出租久一点。"},
    "amenity_inquiry": {
        "en": "My data shows furnishing and tags such as air-cond, cooking allowed, washing machine, internet and near KTM/LRT. Tell me an area and what you need, for example: Setapak with air-cond.",
        "ms": "Data saya menunjukkan perabot dan tag seperti air-cond, boleh masak, mesin basuh, internet dan dekat KTM/LRT. Beritahu kawasan dan keperluan anda, contohnya: Setapak ada air-cond.",
        "ch": "我的资料有家具情况和一些标签，例如冷气、可煮食、洗衣机、网络、靠近KTM/LRT。请告诉我地区和需求，例如：Setapak 有冷气。"},
    "location_transport": {
        "en": "I can only tell whether a listing is tagged near KTM/LRT. Tell me an area and I will look for listings near a station.",
        "ms": "Saya hanya tahu sama ada senarai ditanda dekat KTM/LRT. Beritahu kawasan dan saya cari yang dekat stesen.",
        "ch": "我只能知道房源是否标注靠近KTM/LRT。告诉我地区，我会找靠近车站的房源。"},
    "co_renting_inquiry": {
        "en": "For sharing, look at units with 3 or more rooms and split the rent and bills. Agree with your housemates who signs the tenancy agreement and how bills are shared.",
        "ms": "Untuk berkongsi, pilih unit 3 bilik atau lebih dan bahagi sewa serta bil. Bincang dengan rakan serumah siapa yang menandatangani perjanjian sewa dan bagaimana bil dibahagi.",
        "ch": "合租可以选3房或以上的单位，并分摊租金和账单。请和室友商量谁来签租约以及账单怎么分。"},
    "out_of_scope": {
        "en": "Sorry, I can only help with property and room rentals in Kuala Lumpur and Selangor.",
        "ms": "Maaf, saya hanya boleh membantu dengan sewa rumah dan bilik di Kuala Lumpur dan Selangor.",
        "ch": "抱歉，我只能协助吉隆坡和雪兰莪的租房问题。"},
    "general_greeting": {
        "en": "Hi! I can help you find apartments, condos or rooms in KL & Selangor, estimate deposits, and explain tenancy stamping. Try: Cheras under RM1500.",
        "ms": "Hai! Saya boleh bantu cari rumah atau bilik di KL & Selangor, anggar deposit dan terangkan setem perjanjian sewa. Cuba: Cheras bawah RM1500.",
        "ch": "你好！我可以帮你找吉隆坡和雪兰莪的房源、估算押金、解释租约印花税。试试：Cheras RM1500以下的房子。"},
    "unknown": {
        "en": "Sorry, I am not sure what you mean. Could you rephrase it? If I got it wrong, the team can teach me on the Review page.",
        "ms": "Maaf, saya tidak pasti maksud anda. Boleh cakap dengan cara lain? Jika saya salah, pasukan boleh ajar saya di halaman Review.",
        "ch": "抱歉，我不太明白。可以换个说法吗？如果我答错了，团队可以在左侧 Review 页面教我。"},

}

HEADER = {"en": "Here are the cheapest matches:",
          "ms": "Ini padanan paling murah:",
          "ch": "以下是最便宜的房源："}
HEADER_HIGH = {"en": "Here are the most expensive matches:",
               "ms": "Ini padanan paling mahal:",
               "ch": "以下是最贵的房源："}
NO_RESULT = {"en": "I could not find a listing with those details. Try a higher budget or another area.",
             "ms": "Saya tidak jumpa senarai dengan butiran itu. Cuba bajet lebih tinggi atau kawasan lain.",
             "ch": "找不到符合条件的房源，请试试提高预算或换个地区。"}
DEPOSIT_ESTIMATE = {"en": "For RM{rent} rent, a 2+1 deposit would be about RM{total} (indicative only).",
                    "ms": "Untuk sewa RM{rent}, deposit 2+1 kira-kira RM{total} (anggaran sahaja).",
                    "ch": "以租金RM{rent}计算，2+1押金大约是RM{total}（仅供参考）。"}
    
TONE_PREFIX = {
    "neutral": {"en": "", "ms": "", "ch": ""},
    "casual": {
        "en": "No worries bro, got you covered! ",
        "ms": "Boleh je geng, saya tolong carikan! ",
        "ch": "没问题啦，帮你看看！",
    },
    "urgent": {
        "en": "Got it, let's get you sorted fast! ",
        "ms": "Faham, saya carikan yang paling cepat untuk anda! ",
        "ch": "收到，马上帮你优先找！",
    },
    "frustrated": {
        "en": "I hear you, hunting for a decent place can be stressful. ",
        "ms": "Faham sangat, cari bilik memang boleh buat pening. ",
        "ch": "懂你，找房确实挺让人头疼的。",
    },
}

AUTO_CORRECT_NOTE = {
    "en": "(Auto-corrected '{typed}' -> {matched})",
    "ms": "(Dibetulkan secara automatik '{typed}' -> {matched})",
    "ch": "（已自动将“{typed}”识别为 {matched}）",
}
RELAXED_BUDGET = {
    "en": "No exact match under RM{old}, so I stretched the budget to RM{new}:",
    "ms": "Tiada padanan tepat bawah RM{old}, jadi saya longgarkan bajet ke RM{new}:",
    "ch": "RM{old}以下暂无完全符合的房源，已帮你把预算放宽到 RM{new} 找到最接近的：",
}
RELAXED_TAGS = {
    "en": "No exact match with all requested facilities ({tags}), here are the closest units in that budget:",
    "ms": "Tiada padanan tepat dengan semua kemudahan ({tags}), ini unit paling hampir:",
    "ch": "同时满足所有设施（{tags}）的房源暂无，以下是该预算下最接近的单位：",
}


INTENT_LIST = list(REPLIES.keys())
INTENT_LIST.remove("unknown")
